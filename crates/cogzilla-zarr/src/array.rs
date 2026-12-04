//! High-level [`ZarrArray`] handle for opening Zarr v2/v3 arrays, selecting non-spatial slices
//! by positional index or exact coordinate label, and reading exact half-open [`PixelWindow`]s
//! with native stored dtypes and explicit CF interpretation.

use std::sync::Arc;

use cogzilla_raster::{PixelWindow, Sample, SampleType, SampleValue, Size};

use crate::geo::read_coord_1d_values_with_caps;
use crate::reader::{
    ChunkWindow, ExactInt64NodataList, RawChunkPlanesRequest, ValidRangeFilter,
    read_raw_chunk_planes_with_slices_and_caps, resolve_exact_int64_nodata,
};
use crate::sel::{CfTimeUnits, SelDimSpec, SelMethod, resolve_sel_indices_values};
use crate::select::{ArrangedDims, arrange_dims};
use crate::store::ZarrStore;
use crate::{ArrayMeta, ShardingConfig, ZarrCaps, ZarrError, ZarrHierarchy, ZarrNode};

/// A pinned non-spatial dimension on a [`ZarrArray`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedDim {
    /// Dimension name (or `"axis_{axis}"` when unnamed).
    pub dim: String,
    /// Axis index in the underlying array's shape.
    pub axis: usize,
    /// Zero-based positional index along the dimension.
    pub index: usize,
    /// Resolved coordinate label when selected via [`ZarrArray::select_coord`].
    pub label: Option<String>,
}

/// Native typed pixel buffer for a 2-D [`ZarrWindow`], stored in row-major `(row, col)` order.
#[derive(Debug, Clone, PartialEq)]
pub enum ZarrWindowData {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    ComplexF32(Vec<(f32, f32)>),
    ComplexF64(Vec<(f64, f64)>),
}

impl ZarrWindowData {
    /// Number of pixels stored in this window buffer.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::ComplexF32(v) => v.len(),
            Self::ComplexF64(v) => v.len(),
        }
    }

    /// True if the buffer contains zero pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Read pixel `idx` as a typed [`SampleValue`], or `None` if out of bounds.
    #[inline]
    pub fn value(&self, idx: usize) -> Option<SampleValue> {
        match self {
            Self::U8(v) => v.get(idx).copied().map(SampleValue::U8),
            Self::I8(v) => v.get(idx).copied().map(SampleValue::I8),
            Self::U16(v) => v.get(idx).copied().map(SampleValue::U16),
            Self::I16(v) => v.get(idx).copied().map(SampleValue::I16),
            Self::U32(v) => v.get(idx).copied().map(SampleValue::U32),
            Self::I32(v) => v.get(idx).copied().map(SampleValue::I32),
            Self::U64(v) => v.get(idx).copied().map(SampleValue::U64),
            Self::I64(v) => v.get(idx).copied().map(SampleValue::I64),
            Self::F32(v) => v.get(idx).copied().map(SampleValue::F32),
            Self::F64(v) => v.get(idx).copied().map(SampleValue::F64),
            Self::ComplexF32(v) => v.get(idx).copied().map(|(r, i)| SampleValue::ComplexF32(r, i)),
            Self::ComplexF64(v) => v.get(idx).copied().map(|(r, i)| SampleValue::ComplexF64(r, i)),
        }
    }
}

/// Exact 2-D pixel window read from a [`ZarrArray`], carrying its window origin, shape, native
/// typed samples, and optional CF validity mask.
#[derive(Debug, Clone, PartialEq)]
pub struct ZarrWindow {
    window: PixelWindow,
    dtype: SampleType,
    data: ZarrWindowData,
    valid: Option<Vec<bool>>,
}

impl ZarrWindow {
    /// Window origin `(col_start, row_start)` in the parent array's spatial coordinates.
    #[inline]
    pub const fn origin(&self) -> (u32, u32) {
        (self.window.col_start(), self.window.row_start())
    }

    /// The exact half-open [`PixelWindow`] that was read.
    #[inline]
    pub const fn window(&self) -> &PixelWindow {
        &self.window
    }

    /// Window dimensions (`width × height`).
    #[inline]
    pub const fn size(&self) -> Size {
        self.window.size()
    }

    /// Window width in pixels (columns).
    #[inline]
    pub const fn width(&self) -> u32 {
        self.window.width()
    }

    /// Window height in pixels (rows).
    #[inline]
    pub const fn height(&self) -> u32 {
        self.window.height()
    }

    /// Sample type of the window's stored values.
    #[inline]
    pub const fn dtype(&self) -> SampleType {
        self.dtype
    }

    /// Underlying typed sample buffer.
    #[inline]
    pub const fn data(&self) -> &ZarrWindowData {
        &self.data
    }

    /// Total number of pixels in this window (`width * height`).
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if this window has zero pixels.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Per-pixel validity mask when read through [`ZarrArray::read_cf_window`], or `None` for
    /// raw reads from [`ZarrArray::read_window`].
    #[inline]
    pub fn validity(&self) -> Option<&[bool]> {
        self.valid.as_deref()
    }

    #[inline]
    fn pixel_index(&self, col: u32, row: u32) -> Option<usize> {
        if col >= self.width() || row >= self.height() {
            return None;
        }
        (row as usize)
            .checked_mul(self.width() as usize)?
            .checked_add(col as usize)
    }

    /// Checked validity of window-local pixel `(col, row)`.
    ///
    /// Returns `None` if `(col, row)` is outside this window. For raw reads
    /// ([`ZarrArray::read_window`]), every in-bounds pixel is valid (`Some(true)`), including
    /// plain storage fill values. For CF reads ([`ZarrArray::read_cf_window`]), returns
    /// `Some(false)` for CF missing values, `NaN`, or out-of-`valid_range` samples.
    #[inline]
    pub fn is_valid(&self, col: u32, row: u32) -> Option<bool> {
        let idx = self.pixel_index(col, row)?;
        Some(self.valid.as_ref().is_none_or(|mask| mask[idx]))
    }

    /// Checked typed sample at window-local `(col, row)`, returning both the native
    /// [`SampleValue`] and its validity flag, or `None` if out of bounds.
    #[inline]
    pub fn sample(&self, col: u32, row: u32) -> Option<Sample> {
        let idx = self.pixel_index(col, row)?;
        let value = self.data.value(idx)?;
        let valid = self.valid.as_ref().is_none_or(|mask| mask[idx]);
        Some(Sample { value, valid })
    }

    /// Checked native [`SampleValue`] at window-local `(col, row)`, or `None` if out of bounds.
    #[inline]
    pub fn value(&self, col: u32, row: u32) -> Option<SampleValue> {
        let idx = self.pixel_index(col, row)?;
        self.data.value(idx)
    }

    /// Borrow the contiguous `u8` sample slice if stored as `U8`.
    #[inline]
    pub fn as_u8_slice(&self) -> Option<&[u8]> {
        match &self.data {
            ZarrWindowData::U8(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `i8` sample slice if stored as `I8`.
    #[inline]
    pub fn as_i8_slice(&self) -> Option<&[i8]> {
        match &self.data {
            ZarrWindowData::I8(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `u16` sample slice if stored as `U16`.
    #[inline]
    pub fn as_u16_slice(&self) -> Option<&[u16]> {
        match &self.data {
            ZarrWindowData::U16(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `i16` sample slice if stored as `I16`.
    #[inline]
    pub fn as_i16_slice(&self) -> Option<&[i16]> {
        match &self.data {
            ZarrWindowData::I16(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `u32` sample slice if stored as `U32`.
    #[inline]
    pub fn as_u32_slice(&self) -> Option<&[u32]> {
        match &self.data {
            ZarrWindowData::U32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `i32` sample slice if stored as `I32`.
    #[inline]
    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match &self.data {
            ZarrWindowData::I32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `u64` sample slice if stored as `U64`.
    #[inline]
    pub fn as_u64_slice(&self) -> Option<&[u64]> {
        match &self.data {
            ZarrWindowData::U64(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `i64` sample slice if stored as `I64`.
    #[inline]
    pub fn as_i64_slice(&self) -> Option<&[i64]> {
        match &self.data {
            ZarrWindowData::I64(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `f32` sample slice if stored as `F32`.
    #[inline]
    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match &self.data {
            ZarrWindowData::F32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous `f64` sample slice if stored as `F64`.
    #[inline]
    pub fn as_f64_slice(&self) -> Option<&[f64]> {
        match &self.data {
            ZarrWindowData::F64(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous complex `f32` sample slice if stored as `ComplexF32`.
    #[inline]
    pub fn as_complex_f32_slice(&self) -> Option<&[(f32, f32)]> {
        match &self.data {
            ZarrWindowData::ComplexF32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow the contiguous complex `f64` sample slice if stored as `ComplexF64`.
    #[inline]
    pub fn as_complex_f64_slice(&self) -> Option<&[(f64, f64)]> {
        match &self.data {
            ZarrWindowData::ComplexF64(v) => Some(v),
            _ => None,
        }
    }
}

/// Handle to an opened Zarr v2 or v3 array with optional non-spatial dimension selections.
///
/// Use [`ZarrArray::open`] to open an array at `"/"` (root array) or a child path such as
/// `"/signal"`, pin any non-spatial dimensions with [`ZarrArray::select_index`] or
/// [`ZarrArray::select_coord`], and read exact half-open pixel windows via
/// [`ZarrArray::read_window`] (raw stored dtype and storage fill) or
/// [`ZarrArray::read_cf_window`] (explicit CF missingness, `valid_range`, and scaling).
#[derive(Clone)]
pub struct ZarrArray<'a> {
    store: &'a dyn ZarrStore,
    hierarchy: Arc<ZarrHierarchy>,
    path: String,
    meta: ArrayMeta,
    dims: ArrangedDims,
    selections: Vec<SelectedDim>,
    caps: ZarrCaps,
}

impl std::fmt::Debug for ZarrArray<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZarrArray")
            .field("path", &self.path)
            .field("shape", &self.meta.shape)
            .field("dtype", &self.meta.dtype)
            .field("selections", &self.selections)
            .finish_non_exhaustive()
    }
}

impl<'a> ZarrArray<'a> {
    /// Open a Zarr v2 or v3 array at `path` inside `store`.
    ///
    /// Pass `"/"` or `""` for a bare root array, or a path such as `"/signal"` / `"group/var"`
    /// for an array inside a Zarr group hierarchy.
    pub async fn open(store: &'a dyn ZarrStore, path: &str) -> Result<Self, ZarrError> {
        let hierarchy = ZarrHierarchy::open(store).await?;
        let norm_path = path.trim_matches('/').to_string();
        let meta = match hierarchy.array(&norm_path) {
            Some(m) => m.clone(),
            None if hierarchy.has_unlistable_ancestor(&norm_path) => {
                return Err(ZarrError::UnsupportedOperation {
                    detail: "Zarr store has no consolidated metadata and does not support directory listing; cannot enumerate group children".into(),
                });
            }
            None => {
                let available = hierarchy
                    .nodes
                    .iter()
                    .filter_map(|(k, n)| match n {
                        ZarrNode::Array(_) => Some(if k.is_empty() {
                            "/".to_string()
                        } else {
                            format!("/{k}")
                        }),
                        ZarrNode::Group(_) => None,
                    })
                    .collect();
                return Err(ZarrError::VariableNotFound {
                    requested: path.to_string(),
                    available,
                });
            }
        };
        meta.require_readable()?;
        meta.require_renderable_rank()?;
        let _ = meta.numeric_dtype()?;
        let dims = arrange_dims(&meta)?;
        Ok(Self {
            store,
            hierarchy: Arc::new(hierarchy),
            path: norm_path,
            meta,
            dims,
            selections: Vec::new(),
            caps: ZarrCaps::default(),
        })
    }

    /// Override safety caps for subsequent coordinate and window reads.
    pub fn with_caps(mut self, caps: ZarrCaps) -> Self {
        self.caps = caps;
        self
    }

    /// Normalized path of this array inside the store (`""` for a root array).
    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Underlying array metadata.
    #[inline]
    pub fn meta(&self) -> &ArrayMeta {
        &self.meta
    }

    /// Array shape, slowest-varying dimension first.
    #[inline]
    pub fn shape(&self) -> &[u64] {
        &self.meta.shape
    }

    /// Native stored sample type.
    #[inline]
    pub const fn dtype(&self) -> SampleType {
        self.meta.dtype
    }

    /// Identified spatial `(y, x)` and non-spatial axes.
    #[inline]
    pub const fn dims(&self) -> &ArrangedDims {
        &self.dims
    }

    /// All non-spatial dimensions currently pinned on this array/plane.
    #[inline]
    pub fn selected_dims(&self) -> &[SelectedDim] {
        &self.selections
    }

    /// Inspect the pinned selection for dimension `dim`, if selected.
    #[inline]
    pub fn selected_dim(&self, dim: &str) -> Option<&SelectedDim> {
        self.selections.iter().find(|s| s.dim == dim)
    }

    /// Positional index pinned for dimension `dim`, if selected.
    #[inline]
    pub fn selected_index(&self, dim: &str) -> Option<usize> {
        self.selected_dim(dim).map(|s| s.index)
    }

    /// Resolved coordinate label pinned for dimension `dim`, if selected via
    /// [`ZarrArray::select_coord`].
    #[inline]
    pub fn selected_label(&self, dim: &str) -> Option<&str> {
        self.selected_dim(dim).and_then(|s| s.label.as_deref())
    }

    /// Select a zero-based positional slice `index` along non-spatial dimension `dim`.
    pub fn select_index(&self, dim: &str, index: usize) -> Result<Self, ZarrError> {
        let ns = self.find_non_spatial_dim(dim)?;
        if (index as u64) >= ns.len {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "index {index} out of range for dimension {dim:?} (size {})",
                    ns.len
                ),
            });
        }
        Ok(self.with_selection(SelectedDim {
            dim: dim.to_string(),
            axis: ns.axis,
            index,
            label: None,
        }))
    }

    /// Select a slice along non-spatial dimension `dim` by exact coordinate label.
    ///
    /// Reads the sibling 1-D coordinate array named `dim` in the enclosing Zarr group, preserves
    /// native 64-bit integer coordinate precision, supports descending or unsorted coordinate
    /// axes, and records both the resolved index and label on the returned plane.
    pub async fn select_coord(&self, dim: &str, label: &str) -> Result<Self, ZarrError> {
        let ns = self.find_non_spatial_dim(dim)?;
        let parent = parent_group_path(&self.path);
        let coord_path = if parent.is_empty() {
            dim.to_string()
        } else {
            format!("{parent}/{dim}")
        };
        let coord_meta = self.hierarchy.array(&coord_path).ok_or_else(|| {
            ZarrError::InvalidSelection {
                detail: format!(
                    "dimension {dim:?} has no sibling 1-D coordinate array at {coord_path:?}"
                ),
            }
        })?;
        if coord_meta.rank() != 1 {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "coordinate array {coord_path:?} has rank {}, expected 1",
                    coord_meta.rank()
                ),
            });
        }
        if coord_meta.shape[0] != ns.len {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "coordinate array {coord_path:?} length {} does not match dimension {dim:?} size {}",
                    coord_meta.shape[0], ns.len
                ),
            });
        }

        let coords =
            read_coord_1d_values_with_caps(self.store, &coord_path, coord_meta, &self.caps).await?;
        let cf_time = if coord_meta.is_string() {
            None
        } else {
            CfTimeUnits::from_meta(coord_meta)?
        };
        let spec = SelDimSpec {
            dim: dim.to_string(),
            method: SelMethod::Exact,
            values: vec![label.to_string()],
        };
        let idxs = resolve_sel_indices_values(&spec, &coords, cf_time.as_ref())?;
        let index = *idxs.first().ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("coordinate label {label:?} did not resolve for dimension {dim:?}"),
        })?;
        let resolved_label = coords
            .format_label(index, cf_time.as_ref())
            .or_else(|| Some(label.to_string()));

        Ok(self.with_selection(SelectedDim {
            dim: dim.to_string(),
            axis: ns.axis,
            index,
            label: resolved_label,
        }))
    }

    /// Read an exact half-open [`PixelWindow`] preserving the native stored dtype and samples,
    /// materializing the declared Zarr storage `fill_value` for unwritten chunks.
    ///
    /// Plain storage fill values remain ordinary valid values; CF `_FillValue`, `missing_value`,
    /// `valid_range`, and `scale_factor`/`add_offset` are not applied. Use
    /// [`ZarrArray::read_cf_window`] for explicit CF interpretation.
    pub async fn read_window(&self, window: PixelWindow) -> Result<ZarrWindow, ZarrError> {
        let pinned = self.require_all_non_spatial_pinned()?;
        let array_w = u32::try_from(self.meta.shape[self.dims.x_axis]).map_err(|_| {
            ZarrError::InvalidSelection {
                detail: format!(
                    "array width {} exceeds u32::MAX",
                    self.meta.shape[self.dims.x_axis]
                ),
            }
        })?;
        let array_h = u32::try_from(self.meta.shape[self.dims.y_axis]).map_err(|_| {
            ZarrError::InvalidSelection {
                detail: format!(
                    "array height {} exceeds u32::MAX",
                    self.meta.shape[self.dims.y_axis]
                ),
            }
        })?;
        if window.col_end() > array_w || window.row_end() > array_h {
            return Err(ZarrError::InvalidSelection {
                detail: format!(
                    "window cols {}..{} × rows {}..{} exceeds array spatial extent {array_w}×{array_h}",
                    window.col_start(),
                    window.col_end(),
                    window.row_start(),
                    window.row_end()
                ),
            });
        }

        let sharding = ShardingConfig::from_meta(&self.meta)?;
        let eff_chunks = sharding
            .as_ref()
            .map(|s| s.inner_chunk_shape.as_slice())
            .unwrap_or(&self.meta.chunk_shape);
        let tile_w = u32::try_from(eff_chunks[self.dims.x_axis]).map_err(|_| {
            ZarrError::InvalidSelection {
                detail: format!(
                    "chunk width {} exceeds u32::MAX",
                    eff_chunks[self.dims.x_axis]
                ),
            }
        })?;
        let tile_h = u32::try_from(eff_chunks[self.dims.y_axis]).map_err(|_| {
            ZarrError::InvalidSelection {
                detail: format!(
                    "chunk height {} exceeds u32::MAX",
                    eff_chunks[self.dims.y_axis]
                ),
            }
        })?;
        if tile_w == 0 || tile_h == 0 {
            return Err(ZarrError::InvalidSelection {
                detail: format!("invalid chunk spatial dimensions {tile_w}×{tile_h}"),
            });
        }

        let tx0 = window.col_start() / tile_w;
        let ty0 = window.row_start() / tile_h;
        let tx1 = (window.col_end() - 1) / tile_w;
        let ty1 = (window.row_end() - 1) / tile_h;
        let chunk_window = ChunkWindow {
            ifd_w: array_w,
            ifd_h: array_h,
            tile_w,
            tile_h,
            tx0,
            ty0,
            grid_w: tx1 - tx0 + 1,
            grid_h: ty1 - ty0 + 1,
        };

        let planes = read_raw_chunk_planes_with_slices_and_caps(
            self.store,
            &RawChunkPlanesRequest {
                array_prefix: &self.path,
                meta: &self.meta,
                dims: &self.dims,
                pinned: &pinned,
                window: &chunk_window,
                max_concurrency: 16,
                caps: &self.caps,
            },
        )
        .await?;

        let data = assemble_window_data(&window, &chunk_window, &planes, &self.meta)?;

        Ok(ZarrWindow {
            window,
            dtype: self.meta.dtype,
            data,
            valid: None,
        })
    }

    /// Read an exact half-open [`PixelWindow`] with explicit CF interpretation:
    ///
    /// - Unwritten chunks first materialize the declared Zarr storage `fill_value`.
    /// - Missingness masking follows the Zarr format version:
    ///   - **Zarr v2**: CF `_FillValue`, CF `missing_value`, and `.zarray`'s storage `fill_value`.
    ///   - **Zarr v3**: CF `_FillValue` and CF `missing_value` only (plain `zarr.json` storage
    ///     `fill_value` remains valid unless also declared via a CF attribute or `NaN`).
    /// - Floating-point `NaN` and values outside CF `valid_min`/`valid_max`/`valid_range` are
    ///   marked invalid (`is_valid == Some(false)`).
    /// - If CF `scale_factor` or `add_offset` is present, valid samples are unpacked into `f64`
    ///   (`raw * scale_factor + add_offset`) while invalid samples become `f64::NAN`.
    pub async fn read_cf_window(&self, window: PixelWindow) -> Result<ZarrWindow, ZarrError> {
        let raw = self.read_window(window).await?;
        let exact_int64_nodata = resolve_exact_int64_nodata(&self.meta);
        let nodata_values = self.meta.nodata_values();
        let complex_nodata = self.meta.complex_nodata_values();
        let valid_range = ValidRangeFilter::from_meta(&self.meta);
        let scale_offset = self.meta.scale_offset_f64();

        let len = raw.len();
        let mut valid = vec![true; len];
        compute_cf_validity(
            raw.dtype,
            &raw.data,
            &nodata_values,
            &complex_nodata,
            exact_int64_nodata.as_ref(),
            valid_range,
            &mut valid,
        );

        if let Some((scale, offset)) = scale_offset {
            let scaled = scale_window_to_f64(&raw.data, &valid, scale, offset);
            Ok(ZarrWindow {
                window: raw.window,
                dtype: SampleType::Float64,
                data: ZarrWindowData::F64(scaled),
                valid: Some(valid),
            })
        } else {
            Ok(ZarrWindow {
                window: raw.window,
                dtype: raw.dtype,
                data: raw.data,
                valid: Some(valid),
            })
        }
    }

    fn find_non_spatial_dim(&self, dim: &str) -> Result<&crate::NonSpatialAxis, ZarrError> {
        self.dims
            .non_spatial
            .iter()
            .find(|ns| ns.name.as_deref() == Some(dim))
            .ok_or_else(|| {
                let available: Vec<String> = self
                    .dims
                    .non_spatial
                    .iter()
                    .map(|ns| {
                        ns.name
                            .clone()
                            .unwrap_or_else(|| format!("axis_{}", ns.axis))
                    })
                    .collect();
                ZarrError::InvalidSelection {
                    detail: format!(
                        "unknown non-spatial dimension {dim:?} (available: {available:?})"
                    ),
                }
            })
    }

    fn with_selection(&self, sel: SelectedDim) -> Self {
        let mut next = self.clone();
        if let Some(existing) = next.selections.iter_mut().find(|s| s.axis == sel.axis) {
            *existing = sel;
        } else {
            next.selections.push(sel);
        }
        next
    }

    fn require_all_non_spatial_pinned(&self) -> Result<Vec<(usize, u64)>, ZarrError> {
        let mut pinned = Vec::with_capacity(self.dims.non_spatial.len());
        for ns in &self.dims.non_spatial {
            let Some(sel) = self.selections.iter().find(|s| s.axis == ns.axis) else {
                let name = ns
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("axis_{}", ns.axis));
                return Err(ZarrError::InvalidSelection {
                    detail: format!(
                        "non-spatial dimension {name:?} (axis {}, size {}) must be selected before reading a 2-D window",
                        ns.axis, ns.len
                    ),
                });
            };
            pinned.push((ns.axis, sel.index as u64));
        }
        Ok(pinned)
    }
}

fn parent_group_path(array_path: &str) -> &str {
    match array_path.rsplit_once('/') {
        Some((parent, _)) => parent,
        None => "",
    }
}

fn assemble_window_data(
    window: &PixelWindow,
    cw: &ChunkWindow,
    planes: &[Option<Vec<u8>>],
    meta: &ArrayMeta,
) -> Result<ZarrWindowData, ZarrError> {
    let dtype = meta.dtype;
    let fill_value = meta.fill_value;
    let exact_fill_i64 = if dtype == SampleType::Int64 {
        meta.storage_fill_i64()
    } else {
        None
    };
    let exact_fill_u64 = if dtype == SampleType::Uint64 {
        meta.storage_fill_u64()
    } else {
        None
    };
    let complex_fill = meta.storage_fill_complex();
    let out_w = window.width() as usize;
    let out_h = window.height() as usize;
    let total = out_w
        .checked_mul(out_h)
        .ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("window pixel count overflows usize ({out_w}×{out_h})"),
        })?;
    let elem_size = dtype.bytes_per_sample();

    let copy_into = |out_write: &mut dyn FnMut(usize, &[u8])| {
        for gy in 0..cw.grid_h {
            let ty = cw.ty0 + gy;
            let chunk_y0 = ty * cw.tile_h;
            let chunk_y1 = chunk_y0 + cw.tile_h;
            let y_lo = window.row_start().max(chunk_y0);
            let y_hi = window.row_end().min(chunk_y1);
            for gx in 0..cw.grid_w {
                let tx = cw.tx0 + gx;
                let slot = (gy * cw.grid_w + gx) as usize;
                let Some(plane_bytes) = planes[slot].as_deref() else {
                    continue;
                };
                let chunk_x0 = tx * cw.tile_w;
                let chunk_x1 = chunk_x0 + cw.tile_w;
                let x_lo = window.col_start().max(chunk_x0);
                let x_hi = window.col_end().min(chunk_x1);
                let copy_cols = (x_hi - x_lo) as usize;
                let tile_w = cw.tile_w as usize;
                for y in y_lo..y_hi {
                    let src_row = (y - chunk_y0) as usize;
                    let src_col = (x_lo - chunk_x0) as usize;
                    let dst_row = (y - window.row_start()) as usize;
                    let dst_col = (x_lo - window.col_start()) as usize;
                    let src_off = (src_row * tile_w + src_col) * elem_size;
                    let dst_idx = dst_row * out_w + dst_col;
                    out_write(dst_idx, &plane_bytes[src_off..src_off + copy_cols * elem_size]);
                }
            }
        }
    };

    let fv = fill_value.unwrap_or(0.0);
    match dtype {
        SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            let fill = fv as u8;
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                out[dst_idx..dst_idx + bytes.len()].copy_from_slice(bytes);
            });
            Ok(ZarrWindowData::U8(out))
        }
        SampleType::Int8 => {
            let fill = fv as i8;
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, &b) in bytes.iter().enumerate() {
                    out[dst_idx + i] = b as i8;
                }
            });
            Ok(ZarrWindowData::I8(out))
        }
        SampleType::Uint12 | SampleType::Uint16 => {
            let fill = fv as u16;
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(2).enumerate() {
                    out[dst_idx + i] = u16::from_ne_bytes([c[0], c[1]]);
                }
            });
            Ok(ZarrWindowData::U16(out))
        }
        SampleType::Int16 => {
            let fill = fv as i16;
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(2).enumerate() {
                    out[dst_idx + i] = i16::from_ne_bytes([c[0], c[1]]);
                }
            });
            Ok(ZarrWindowData::I16(out))
        }
        SampleType::Uint32 => {
            let fill = fv as u32;
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(4).enumerate() {
                    out[dst_idx + i] = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                }
            });
            Ok(ZarrWindowData::U32(out))
        }
        SampleType::Int32 => {
            let fill = fv as i32;
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(4).enumerate() {
                    out[dst_idx + i] = i32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                }
            });
            Ok(ZarrWindowData::I32(out))
        }
        SampleType::Uint64 => {
            let fill = exact_fill_u64.unwrap_or(fv as u64);
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(8).enumerate() {
                    out[dst_idx + i] =
                        u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                }
            });
            Ok(ZarrWindowData::U64(out))
        }
        SampleType::Int64 => {
            let fill = exact_fill_i64.unwrap_or(fv as i64);
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(8).enumerate() {
                    out[dst_idx + i] =
                        i64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                }
            });
            Ok(ZarrWindowData::I64(out))
        }
        SampleType::Float16 => {
            let fill = half::f16::from_f64(fv).to_f32();
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(2).enumerate() {
                    out[dst_idx + i] = half::f16::from_ne_bytes([c[0], c[1]]).to_f32();
                }
            });
            Ok(ZarrWindowData::F32(out))
        }
        SampleType::Float32 => {
            let fill = fv as f32;
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(4).enumerate() {
                    out[dst_idx + i] = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                }
            });
            Ok(ZarrWindowData::F32(out))
        }
        SampleType::Float64 => {
            let mut out = vec![fv; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(8).enumerate() {
                    out[dst_idx + i] =
                        f64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                }
            });
            Ok(ZarrWindowData::F64(out))
        }
        SampleType::CInt16 => {
            let (re, im) = complex_fill.unwrap_or((fv, 0.0));
            let fill = (re as f32, im as f32);
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(4).enumerate() {
                    let re = f32::from(i16::from_ne_bytes([c[0], c[1]]));
                    let im = f32::from(i16::from_ne_bytes([c[2], c[3]]));
                    out[dst_idx + i] = (re, im);
                }
            });
            Ok(ZarrWindowData::ComplexF32(out))
        }
        SampleType::CFloat32 => {
            let (re, im) = complex_fill.unwrap_or((fv, 0.0));
            let fill = (re as f32, im as f32);
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(8).enumerate() {
                    let re = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                    let im = f32::from_ne_bytes([c[4], c[5], c[6], c[7]]);
                    out[dst_idx + i] = (re, im);
                }
            });
            Ok(ZarrWindowData::ComplexF32(out))
        }
        SampleType::CInt32 => {
            let fill = complex_fill.unwrap_or((fv, 0.0));
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(8).enumerate() {
                    let re = f64::from(i32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
                    let im = f64::from(i32::from_ne_bytes([c[4], c[5], c[6], c[7]]));
                    out[dst_idx + i] = (re, im);
                }
            });
            Ok(ZarrWindowData::ComplexF64(out))
        }
        SampleType::CFloat64 => {
            let fill = complex_fill.unwrap_or((fv, 0.0));
            let mut out = vec![fill; total];
            copy_into(&mut |dst_idx, bytes| {
                for (i, c) in bytes.chunks_exact(16).enumerate() {
                    let re = f64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    let im = f64::from_ne_bytes([
                        c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15],
                    ]);
                    out[dst_idx + i] = (re, im);
                }
            });
            Ok(ZarrWindowData::ComplexF64(out))
        }
    }
}

#[inline]
fn is_f64_valid(v: f64, nodata: &[f64], valid_range: ValidRangeFilter) -> bool {
    if v.is_nan() {
        return false;
    }
    if nodata.iter().any(|&nd| !nd.is_nan() && v == nd) {
        return false;
    }
    !valid_range.rejects_f64(v)
}

fn compute_cf_validity(
    dtype: SampleType,
    data: &ZarrWindowData,
    nodata_values: &[f64],
    complex_nodata: &[(f64, f64)],
    exact_int64_nodata: Option<&ExactInt64NodataList>,
    valid_range: ValidRangeFilter,
    valid: &mut [bool],
) {
    match data {
        ZarrWindowData::U8(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_range);
            }
        }
        ZarrWindowData::I8(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_range);
            }
        }
        ZarrWindowData::U16(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_range);
            }
        }
        ZarrWindowData::I16(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_range);
            }
        }
        ZarrWindowData::U32(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_range);
            }
        }
        ZarrWindowData::I32(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_range);
            }
        }
        ZarrWindowData::I64(vals) => {
            let exact = match exact_int64_nodata {
                Some(ExactInt64NodataList::I64(list)) => list.as_slice(),
                _ => &[],
            };
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = !exact.contains(v) && !valid_range.rejects_i64(*v);
            }
        }
        ZarrWindowData::U64(vals) => {
            let exact = match exact_int64_nodata {
                Some(ExactInt64NodataList::U64(list)) => list.as_slice(),
                _ => &[],
            };
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = !exact.contains(v) && !valid_range.rejects_u64(*v);
            }
        }
        ZarrWindowData::F32(vals) => {
            // Quantize CF nodata sentinels to packed sample precision so e.g. `0.1_f32` or
            // `half::f16::from_f64(0.1)` matches `_FillValue: 0.1` / `missing_value: 0.1` (#1882).
            // Drop finite sentinels that overflow to ±Inf in the narrower packed dtype so they
            // cannot spuriously mask stored ±Inf samples.
            let nd_f32s: Vec<f32> = nodata_values
                .iter()
                .filter_map(|&v| {
                    if v.is_nan() {
                        return None;
                    }
                    let q = match dtype {
                        SampleType::Float16 => half::f16::from_f64(v).to_f32(),
                        _ => v as f32,
                    };
                    if v.is_finite() && !q.is_finite() {
                        return None;
                    }
                    Some(q)
                })
                .collect();
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = !v.is_nan()
                    && !nd_f32s.contains(v)
                    && !valid_range.rejects_f64(f64::from(*v));
            }
        }
        ZarrWindowData::F64(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(*v, nodata_values, valid_range);
            }
        }
        ZarrWindowData::ComplexF32(vals) => {
            for (&(re, im), ok) in vals.iter().zip(valid.iter_mut()) {
                if !re.is_finite() || !im.is_finite() {
                    *ok = false;
                } else {
                    *ok = !complex_nodata.iter().any(|&(nd_re, nd_im)| {
                        !nd_re.is_nan()
                            && !nd_im.is_nan()
                            && re == (nd_re as f32)
                            && im == (nd_im as f32)
                    });
                }
            }
        }
        ZarrWindowData::ComplexF64(vals) => {
            for (&(re, im), ok) in vals.iter().zip(valid.iter_mut()) {
                if !re.is_finite() || !im.is_finite() {
                    *ok = false;
                } else {
                    *ok = !complex_nodata.iter().any(|&(nd_re, nd_im)| {
                        !nd_re.is_nan() && !nd_im.is_nan() && re == nd_re && im == nd_im
                    });
                }
            }
        }
    }
}

fn scale_window_to_f64(
    data: &ZarrWindowData,
    valid: &[bool],
    scale: f64,
    offset: f64,
) -> Vec<f64> {
    let apply = |raw: f64, ok: bool| if ok { raw * scale + offset } else { f64::NAN };
    match data {
        ZarrWindowData::U8(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(f64::from(x), ok))
            .collect(),
        ZarrWindowData::I8(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(f64::from(x), ok))
            .collect(),
        ZarrWindowData::U16(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(f64::from(x), ok))
            .collect(),
        ZarrWindowData::I16(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(f64::from(x), ok))
            .collect(),
        ZarrWindowData::U32(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(f64::from(x), ok))
            .collect(),
        ZarrWindowData::I32(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(f64::from(x), ok))
            .collect(),
        ZarrWindowData::U64(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(x as f64, ok))
            .collect(),
        ZarrWindowData::I64(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(x as f64, ok))
            .collect(),
        ZarrWindowData::F32(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(f64::from(x), ok))
            .collect(),
        ZarrWindowData::F64(v) => v
            .iter()
            .zip(valid)
            .map(|(&x, &ok)| apply(x, ok))
            .collect(),
        ZarrWindowData::ComplexF32(v) => v
            .iter()
            .zip(valid)
            .map(|(&(r, i), &ok)| apply(f64::from(r).hypot(f64::from(i)), ok))
            .collect(),
        ZarrWindowData::ComplexF64(v) => v
            .iter()
            .zip(valid)
            .map(|(&(r, i), &ok)| apply(r.hypot(i), ok))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    #[test]
    fn parent_group_path_splits_nested_and_root_paths() {
        assert_eq!(parent_group_path(""), "");
        assert_eq!(parent_group_path("temp"), "");
        assert_eq!(parent_group_path("g/temp"), "g");
        assert_eq!(parent_group_path("a/b/c/temp"), "a/b/c");
    }

    #[test]
    fn window_data_and_window_accessors_cover_all_variants_and_bounds() {
        let win = PixelWindow::new(2..4, 3..4).unwrap();

        let cases: Vec<(SampleType, ZarrWindowData, SampleValue)> = vec![
            (SampleType::Uint8, ZarrWindowData::U8(vec![1, 2]), SampleValue::U8(2)),
            (SampleType::Int8, ZarrWindowData::I8(vec![-1, 2]), SampleValue::I8(2)),
            (SampleType::Uint16, ZarrWindowData::U16(vec![1, 2]), SampleValue::U16(2)),
            (SampleType::Int16, ZarrWindowData::I16(vec![-1, 2]), SampleValue::I16(2)),
            (SampleType::Uint32, ZarrWindowData::U32(vec![1, 2]), SampleValue::U32(2)),
            (SampleType::Int32, ZarrWindowData::I32(vec![-1, 2]), SampleValue::I32(2)),
            (SampleType::Uint64, ZarrWindowData::U64(vec![1, 2]), SampleValue::U64(2)),
            (SampleType::Int64, ZarrWindowData::I64(vec![-1, 2]), SampleValue::I64(2)),
            (SampleType::Float32, ZarrWindowData::F32(vec![1.0, 2.5]), SampleValue::F32(2.5)),
            (SampleType::Float64, ZarrWindowData::F64(vec![1.0, 2.5]), SampleValue::F64(2.5)),
            (
                SampleType::CFloat32,
                ZarrWindowData::ComplexF32(vec![(1.0, 0.0), (3.0, 4.0)]),
                SampleValue::ComplexF32(3.0, 4.0),
            ),
            (
                SampleType::CFloat64,
                ZarrWindowData::ComplexF64(vec![(1.0, 0.0), (3.0, 4.0)]),
                SampleValue::ComplexF64(3.0, 4.0),
            ),
        ];

        for (dtype, data, expected_second) in cases {
            assert_eq!(data.len(), 2);
            assert!(!data.is_empty());
            assert_eq!(data.value(1), Some(expected_second));
            assert_eq!(data.value(2), None);

            let zw = ZarrWindow {
                window: win.clone(),
                dtype,
                data,
                valid: Some(vec![true, false]),
            };
            assert_eq!(zw.origin(), (2, 3));
            assert_eq!(zw.window(), &win);
            assert_eq!(zw.size(), Size::new(2, 1));
            assert_eq!((zw.width(), zw.height()), (2, 1));
            assert_eq!(zw.dtype(), dtype);
            assert_eq!(zw.len(), 2);
            assert!(!zw.is_empty());
            assert_eq!(zw.validity(), Some(&[true, false][..]));
            assert_eq!(zw.is_valid(0, 0), Some(true));
            assert_eq!(zw.is_valid(1, 0), Some(false));
            assert_eq!(zw.is_valid(2, 0), None);
            assert_eq!(zw.is_valid(0, 1), None);
            assert_eq!(zw.value(1, 0), Some(expected_second));
            assert_eq!(zw.value(2, 0), None);
            assert_eq!(
                zw.sample(1, 0),
                Some(Sample {
                    value: expected_second,
                    valid: false,
                })
            );
            assert_eq!(zw.sample(2, 0), None);
        }

        // Typed slice accessors match only their own variant
        let u8_win = ZarrWindow {
            window: win,
            dtype: SampleType::Uint8,
            data: ZarrWindowData::U8(vec![7, 8]),
            valid: None,
        };
        assert_eq!(u8_win.as_u8_slice(), Some(&[7_u8, 8][..]));
        assert!(u8_win.as_i8_slice().is_none());
        assert!(u8_win.as_u16_slice().is_none());
        assert!(u8_win.as_i16_slice().is_none());
        assert!(u8_win.as_u32_slice().is_none());
        assert!(u8_win.as_i32_slice().is_none());
        assert!(u8_win.as_u64_slice().is_none());
        assert!(u8_win.as_i64_slice().is_none());
        assert!(u8_win.as_f32_slice().is_none());
        assert!(u8_win.as_f64_slice().is_none());
        assert!(u8_win.as_complex_f32_slice().is_none());
        assert!(u8_win.as_complex_f64_slice().is_none());
        // Raw read (valid: None) treats all in-bounds pixels as valid
        assert_eq!(u8_win.is_valid(0, 0), Some(true));
        assert_eq!(u8_win.is_valid(1, 0), Some(true));
    }

    #[test]
    fn cf_validity_and_scaling_handle_nodata_valid_range_exact_int64_and_complex() {
        let none_range = ValidRangeFilter::default();
        let range_0_10 = ValidRangeFilter {
            min: Some(crate::select::ExactValidBound::Float(0.0)),
            max: Some(crate::select::ExactValidBound::Float(10.0)),
        };
        assert!(!is_f64_valid(f64::NAN, &[], none_range));
        assert!(!is_f64_valid(-9999.0, &[-9999.0, f64::NAN], none_range));
        assert!(is_f64_valid(0.0, &[f64::NAN], range_0_10));
        assert!(is_f64_valid(10.0, &[], range_0_10));
        assert!(!is_f64_valid(-0.1, &[], range_0_10));
        assert!(!is_f64_valid(10.1, &[], range_0_10));

        // Exact i64 nodata distinguishes values above 2^53
        let big_nd: i64 = (1_i64 << 55) + 1;
        let big_ok: i64 = (1_i64 << 55) + 2;
        let data_i64 = ZarrWindowData::I64(vec![big_nd, big_ok]);
        let mut valid_i64 = vec![true; 2];
        compute_cf_validity(
            SampleType::Int64,
            &data_i64,
            &[],
            &[],
            Some(&ExactInt64NodataList::I64(vec![big_nd])),
            none_range,
            &mut valid_i64,
        );
        assert_eq!(valid_i64, vec![false, true]);

        // Exact u64 nodata
        let ubig_nd: u64 = (1_u64 << 55) + 3;
        let ubig_ok: u64 = (1_u64 << 55) + 4;
        let data_u64 = ZarrWindowData::U64(vec![ubig_nd, ubig_ok]);
        let mut valid_u64 = vec![true; 2];
        compute_cf_validity(
            SampleType::Uint64,
            &data_u64,
            &[],
            &[],
            Some(&ExactInt64NodataList::U64(vec![ubig_nd])),
            none_range,
            &mut valid_u64,
        );
        assert_eq!(valid_u64, vec![false, true]);

        // Complex validity checks finiteness and scaling uses hypot magnitude
        let data_c = ZarrWindowData::ComplexF32(vec![(3.0, 4.0), (f32::NAN, 1.0), (1.0, f32::INFINITY)]);
        let mut valid_c = vec![true; 3];
        compute_cf_validity(
            SampleType::CFloat32,
            &data_c,
            &[],
            &[],
            None,
            none_range,
            &mut valid_c,
        );
        assert_eq!(valid_c, vec![true, false, false]);
        let scaled_c = scale_window_to_f64(&data_c, &valid_c, 2.0, 1.0);
        assert_eq!(scaled_c[0], 11.0);
        assert!(scaled_c[1].is_nan());
        assert!(scaled_c[2].is_nan());
    }

    #[tokio::test]
    async fn open_select_and_read_window_and_cf_window_end_to_end() {
        let mut store = MemoryStore::new();
        // 3-D array [time=2, y=4, x=4] chunked [1, 2, 2], i16 with fill_value = -100,
        // CF _FillValue = -999, valid_range = [0, 100], scale_factor = 0.5, add_offset = 10.0.
        let root = serde_json::json!({
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {},
            "consolidated_metadata": {
                "kind": "inline",
                "metadata": {
                    "time": {
                        "zarr_format": 3, "node_type": "array", "shape": [2],
                        "data_type": "int64",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": 0,
                        "dimension_names": ["time"],
                        "attributes": {}
                    },
                    "temp": {
                        "zarr_format": 3, "node_type": "array", "shape": [2, 4, 4],
                        "data_type": "int16",
                        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 2, 2]}},
                        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                        "fill_value": -100,
                        "dimension_names": ["time", "y", "x"],
                        "attributes": {
                            "_FillValue": -999,
                            "valid_range": [-200, 100],
                            "scale_factor": 0.5,
                            "add_offset": 10.0
                        }
                    }
                }
            }
        });
        store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
        // Descending time coords [200, 100]
        let time_bytes: Vec<u8> = [200_i64, 100_i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        store.insert("time/c/0", time_bytes);

        // Write only chunk (t=1, ty=0, tx=0): [[10, -999], [200, 20]]
        // Leave chunk (t=1, ty=0, tx=1) unwritten -> materialized as storage fill_value (-100)
        let chunk_100: Vec<u8> = [10_i16, -999_i16, 200_i16, 20_i16]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        store.insert("temp/c/1/0/0", chunk_100);

        // Missing array path lists available arrays
        let miss = ZarrArray::open(&store, "/nope").await.unwrap_err();
        assert!(matches!(
            miss,
            ZarrError::VariableNotFound { ref requested, ref available }
                if requested == "/nope" && available.contains(&"/temp".to_string())
        ));

        let arr = ZarrArray::open(&store, "/temp").await.unwrap();
        assert_eq!(arr.path(), "temp");
        assert_eq!(arr.shape(), &[2, 4, 4]);
        assert_eq!(arr.dtype(), SampleType::Int16);
        assert!(arr.selected_dims().is_empty());

        // Reading before pinning non-spatial dim fails
        let win = PixelWindow::new(0..3, 0..2).unwrap();
        assert!(matches!(
            arr.read_window(win.clone()).await,
            Err(ZarrError::InvalidSelection { .. })
        ));

        // Out-of-range index and unknown dim fail
        assert!(arr.select_index("time", 2).is_err());
        assert!(arr.select_index("band", 0).is_err());

        // select_index and replacing an existing selection
        let p0 = arr.select_index("time", 0).unwrap();
        assert_eq!(p0.selected_index("time"), Some(0));
        assert_eq!(p0.selected_label("time"), None);
        let p1_idx = p0.select_index("time", 1).unwrap();
        assert_eq!(p1_idx.selected_dims().len(), 1);
        assert_eq!(p1_idx.selected_index("time"), Some(1));

        // select_coord resolves descending coordinate "100" -> index 1
        let plane = arr.select_coord("time", "100").await.unwrap();
        assert_eq!(plane.selected_index("time"), Some(1));
        assert_eq!(plane.selected_label("time"), Some("100"));

        // Out-of-bounds window fails
        let oob = PixelWindow::new(2..5, 0..2).unwrap();
        assert!(matches!(
            plane.read_window(oob).await,
            Err(ZarrError::InvalidSelection { .. })
        ));

        // Raw read_window spans written chunk (tx=0) and unwritten chunk (tx=1 -> fill -100)
        let raw = plane.read_window(win.clone()).await.unwrap();
        assert_eq!(raw.dtype(), SampleType::Int16);
        assert_eq!(raw.validity(), None);
        assert_eq!(raw.as_i16_slice(), Some(&[10, -999, -100, 200, 20, -100][..]));

        // CF read_cf_window:
        // -999 -> invalid (_FillValue), 200 -> invalid (> valid_max 100),
        // -100 -> valid (Zarr v3 storage fill is NOT nodata, and inside valid_range [-200, 100])
        // valid samples scaled by * 0.5 + 10.0; invalid samples become NaN
        let cf = plane.read_cf_window(win).await.unwrap();
        assert_eq!(cf.dtype(), SampleType::Float64);
        assert_eq!(
            cf.validity(),
            Some(&[true, false, true, false, true, true][..])
        );
        let vals = cf.as_f64_slice().unwrap();
        assert_eq!(vals[0], 15.0);
        assert!(vals[1].is_nan());
        assert_eq!(vals[2], -40.0);
        assert!(vals[3].is_nan());
        assert_eq!(vals[4], 20.0);
        assert_eq!(vals[5], -40.0);
    }

    #[tokio::test]
    async fn root_v2_array_read_cf_window_treats_storage_fill_value_as_nodata() {
        let mut store = MemoryStore::new();
        let zarray = serde_json::json!({
            "zarr_format": 2,
            "shape": [2, 2],
            "chunks": [2, 2],
            "dtype": "<f4",
            "compressor": null,
            "fill_value": -9999.0,
            "order": "C",
            "filters": null
        });
        store.insert(".zarray", serde_json::to_vec(&zarray).unwrap());
        let chunk: Vec<u8> = [1.0_f32, -9999.0, f32::NAN, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        store.insert("0.0", chunk);

        let arr = ZarrArray::open(&store, "/").await.unwrap();
        assert_eq!(arr.path(), "");
        let win = PixelWindow::new(0..2, 0..2).unwrap();

        let raw = arr.read_window(win.clone()).await.unwrap();
        assert_eq!(raw.validity(), None);
        assert_eq!(raw.as_f32_slice().unwrap()[1], -9999.0);

        let cf = arr.read_cf_window(win).await.unwrap();
        assert_eq!(cf.dtype(), SampleType::Float32);
        assert_eq!(cf.validity(), Some(&[true, false, false, true][..]));
    }

    #[tokio::test]
    async fn read_cf_window_float32_packed_precision_bounds_and_sentinels_1882() {
        let make_store = |attrs: serde_json::Value, row: [f32; 4]| {
            let mut store = MemoryStore::new();
            let root = serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
            });
            let elev = serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": "float32",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "fill_value": 0,
                "dimension_names": ["y", "x"],
                "attributes": attrs,
            });
            store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
            store.insert("elev/zarr.json", serde_json::to_vec(&elev).unwrap());
            let chunk: Vec<u8> = row
                .into_iter()
                .chain(row)
                .flat_map(f32::to_le_bytes)
                .collect();
            store.insert("elev/c/0/0", chunk);
            store
        };

        let row = [0.1_f32, 0.1_f32.next_up(), 0.05_f32, 0.09_f32];
        let win = PixelWindow::new(0..4, 0..2).unwrap();

        // Issue #1882 reproducer: inclusive valid_max = 0.1 accepts 0.1_f32 and rejects next_up()
        let store = make_store(serde_json::json!({"valid_max": 0.1}), row);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let raw = arr.read_window(win.clone()).await.unwrap();
        assert_eq!(raw.dtype(), SampleType::Float32);
        assert_eq!(raw.validity(), None);
        assert_eq!(
            raw.as_f32_slice(),
            Some(&[row[0], row[1], row[2], row[3], row[0], row[1], row[2], row[3]][..])
        );
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(cf.dtype(), SampleType::Float32);
        assert_eq!(
            cf.validity(),
            Some(&[true, false, true, true, true, false, true, true][..])
        );

        // Issue #1882 reproducer: _FillValue = 0.1 masks 0.1_f32 and keeps next_up()
        let store = make_store(serde_json::json!({"_FillValue": 0.1}), row);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[false, true, true, true, false, true, true, true][..])
        );

        // missing_value = 0.1 also matches in packed f32 precision
        let store = make_store(serde_json::json!({"missing_value": 0.1}), row);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[false, true, true, true, false, true, true, true][..])
        );

        // Inclusive valid_min = 0.7 (where 0.7_f32 < 0.7_f64) accepts 0.7_f32 and rejects next_down()
        let min_row = [0.7_f32, 0.7_f32.next_up(), 0.7_f32.next_down(), 0.9_f32];
        let store = make_store(serde_json::json!({"valid_min": 0.7}), min_row);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[true, true, false, true, true, true, false, true][..])
        );

        // Finite sentinel overflowing f32 range (1e39) must not spuriously mask stored ±Inf
        let inf_row = [f32::INFINITY, f32::NEG_INFINITY, 0.0_f32, 1.0_f32];
        let store = make_store(serde_json::json!({"_FillValue": 1e39}), inf_row);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[true, true, true, true, true, true, true, true][..])
        );

        // Bounds & sentinels are evaluated in packed f32 precision BEFORE scale_factor / add_offset
        let store = make_store(
            serde_json::json!({
                "valid_max": 0.1,
                "_FillValue": 0.05,
                "scale_factor": 10.0,
                "add_offset": 1.0
            }),
            row,
        );
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win).await.unwrap();
        assert_eq!(cf.dtype(), SampleType::Float64);
        assert_eq!(
            cf.validity(),
            Some(&[true, false, false, true, true, false, false, true][..])
        );
        let vals = cf.as_f64_slice().unwrap();
        assert_eq!(vals[0], f64::from(0.1_f32) * 10.0 + 1.0);
        assert!(vals[1].is_nan());
        assert!(vals[2].is_nan());
        assert_eq!(vals[3], f64::from(0.09_f32) * 10.0 + 1.0);
    }

    #[tokio::test]
    async fn read_cf_window_float16_packed_precision_bounds_and_sentinels_1882() {
        let make_store = |attrs: serde_json::Value, row: [half::f16; 4]| {
            let mut store = MemoryStore::new();
            let root = serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
            });
            let elev = serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 4],
                "data_type": "float16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 4]}},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "fill_value": 0,
                "dimension_names": ["y", "x"],
                "attributes": attrs,
            });
            store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
            store.insert("elev/zarr.json", serde_json::to_vec(&elev).unwrap());
            let chunk: Vec<u8> = row
                .into_iter()
                .chain(row)
                .flat_map(half::f16::to_le_bytes)
                .collect();
            store.insert("elev/c/0/0", chunk);
            store
        };

        let win = PixelWindow::new(0..4, 0..2).unwrap();

        // 0.3 rounds UP in f16 (0.300048828125 > 0.3), exercising the valid_max boundary
        let f16_03 = half::f16::from_f64(0.3);
        let f16_03_above = half::f16::from_bits(f16_03.to_bits() + 1);
        let f16_03_below = half::f16::from_bits(f16_03.to_bits() - 1);
        let f16_01 = half::f16::from_f64(0.1);
        let row_03 = [f16_03, f16_03_above, f16_03_below, f16_01];

        let store = make_store(serde_json::json!({"valid_max": 0.3}), row_03);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let raw = arr.read_window(win.clone()).await.unwrap();
        assert_eq!(raw.dtype(), SampleType::Float16);
        assert_eq!(raw.validity(), None);
        let expected_raw: Vec<f32> = row_03
            .into_iter()
            .chain(row_03)
            .map(half::f16::to_f32)
            .collect();
        assert_eq!(raw.as_f32_slice(), Some(expected_raw.as_slice()));

        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(cf.dtype(), SampleType::Float16);
        assert_eq!(
            cf.validity(),
            Some(&[true, false, true, true, true, false, true, true][..])
        );

        let store = make_store(serde_json::json!({"_FillValue": 0.3}), row_03);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[false, true, true, true, false, true, true, true][..])
        );

        let store = make_store(serde_json::json!({"missing_value": 0.3}), row_03);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[false, true, true, true, false, true, true, true][..])
        );

        // 0.1 rounds DOWN in f16 (0.0999755859375 < 0.1), exercising the valid_min boundary
        let f16_01_above = half::f16::from_bits(f16_01.to_bits() + 1);
        let f16_01_below = half::f16::from_bits(f16_01.to_bits() - 1);
        let row_01 = [f16_01, f16_01_above, f16_01_below, f16_03];

        let store = make_store(serde_json::json!({"valid_min": 0.1}), row_01);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[true, true, false, true, true, true, false, true][..])
        );

        // valid_max = 0.1 also accepts f16(0.1) and rejects immediately-above f16_01_above
        let store = make_store(serde_json::json!({"valid_max": 0.1}), row_01);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[true, false, true, false, true, false, true, false][..])
        );

        // Finite sentinel overflowing f16 range (65520.0) must not spuriously mask stored ±Inf
        let inf_row = [
            half::f16::INFINITY,
            half::f16::NEG_INFINITY,
            half::f16::from_f64(0.0),
            f16_01,
        ];
        let store = make_store(serde_json::json!({"_FillValue": 65520.0}), inf_row);
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(win.clone()).await.unwrap();
        assert_eq!(
            cf.validity(),
            Some(&[true, true, true, true, true, true, true, true][..])
        );

        // Unwritten Float16 chunk with storage fill_value = 0.3 materializes at f16 precision,
        // stays valid without CF _FillValue, and is masked when CF _FillValue = 0.3 is set
        let make_unwritten_f16_store = |attrs: serde_json::Value| {
            let mut store = MemoryStore::new();
            let root = serde_json::json!({
                "zarr_format": 3,
                "node_type": "group",
            });
            let elev = serde_json::json!({
                "zarr_format": 3,
                "node_type": "array",
                "shape": [2, 2],
                "data_type": "float16",
                "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
                "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                "fill_value": 0.3,
                "dimension_names": ["y", "x"],
                "attributes": attrs,
            });
            store.insert("zarr.json", serde_json::to_vec(&root).unwrap());
            store.insert("elev/zarr.json", serde_json::to_vec(&elev).unwrap());
            store
        };
        let hole_win = PixelWindow::new(0..2, 0..2).unwrap();
        let expected_fill = f16_03.to_f32();
        assert_eq!(f64::from(expected_fill), 0.300_048_828_125_f64);

        let store = make_unwritten_f16_store(serde_json::json!({}));
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let raw = arr.read_window(hole_win.clone()).await.unwrap();
        assert_eq!(raw.as_f32_slice(), Some(&[expected_fill; 4][..]));
        let cf = arr.read_cf_window(hole_win.clone()).await.unwrap();
        assert_eq!(cf.as_f32_slice(), Some(&[expected_fill; 4][..]));
        assert_eq!(cf.validity(), Some(&[true, true, true, true][..]));

        let store = make_unwritten_f16_store(serde_json::json!({"_FillValue": 0.3}));
        let arr = ZarrArray::open(&store, "elev").await.unwrap();
        let cf = arr.read_cf_window(hole_win).await.unwrap();
        assert_eq!(cf.validity(), Some(&[false, false, false, false][..]));
    }
}
