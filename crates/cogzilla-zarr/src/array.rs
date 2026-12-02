//! High-level [`ZarrArray`] handle for opening Zarr v2/v3 arrays, selecting non-spatial slices
//! by positional index or exact coordinate label, and reading exact half-open [`PixelWindow`]s
//! with native stored dtypes and explicit CF interpretation.

use std::sync::Arc;

use cogzilla_raster::{PixelWindow, Sample, SampleType, SampleValue, Size};

use crate::geo::read_coord_1d_values_with_caps;
use crate::reader::{
    ChunkWindow, ExactInt64NodataList, RawChunkPlanesRequest,
    read_raw_chunk_planes_with_slices_and_caps,
    resolve_exact_int64_nodata,
};
use crate::sel::{CfTimeUnits, SelDimSpec, SelMethod, resolve_sel_indices_values};
use crate::select::{ArrangedDims, arrange_dims, valid_min_max};
use crate::store::ZarrStore;
use crate::{ArrayMeta, ShardingConfig, ZarrCaps, ZarrError, ZarrHierarchy, ZarrNode, ZarrVersion};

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

        let exact_fill_i64 = if self.meta.dtype == SampleType::Int64 {
            resolve_exact_storage_fill_i64(self.store, &self.path, &self.meta).await
        } else {
            None
        };
        let exact_fill_u64 = if self.meta.dtype == SampleType::Uint64 {
            resolve_exact_storage_fill_u64(self.store, &self.path, &self.meta).await
        } else {
            None
        };

        let data = assemble_window_data(
            &window,
            &chunk_window,
            &planes,
            self.meta.dtype,
            self.meta.fill_value,
            exact_fill_i64,
            exact_fill_u64,
        )?;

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
        let exact_int64_nodata =
            resolve_exact_int64_nodata(self.store, &self.path, &self.meta).await;
        let nodata_values = self.meta.nodata_values();
        let (valid_min, valid_max) = valid_min_max(&self.meta);
        let scale_offset = self.meta.scale_offset_f64();

        let len = raw.len();
        let mut valid = vec![true; len];
        compute_cf_validity(
            &raw.data,
            &nodata_values,
            exact_int64_nodata.as_ref(),
            valid_min,
            valid_max,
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

async fn resolve_exact_storage_fill_i64(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
) -> Option<i64> {
    let fv = meta.fill_value?;
    if fv.is_finite() && fv.abs() >= 9_007_199_254_740_992.0 {
        let meta_file = match meta.version {
            ZarrVersion::V2 => ".zarray",
            ZarrVersion::V3 => "zarr.json",
        };
        let meta_key = if prefix.is_empty() {
            meta_file.to_string()
        } else {
            format!("{prefix}/{meta_file}")
        };
        if let Ok(Some(raw)) = store.get(&meta_key).await
            && let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&raw)
            && let Some(v) = parsed.get("fill_value").and_then(serde_json::Value::as_i64)
        {
            return Some(v);
        }
    }
    cogzilla_raster::exact_i64_from_f64(fv)
}

async fn resolve_exact_storage_fill_u64(
    store: &dyn ZarrStore,
    prefix: &str,
    meta: &ArrayMeta,
) -> Option<u64> {
    let fv = meta.fill_value?;
    if fv.is_finite() && fv.abs() >= 9_007_199_254_740_992.0 {
        let meta_file = match meta.version {
            ZarrVersion::V2 => ".zarray",
            ZarrVersion::V3 => "zarr.json",
        };
        let meta_key = if prefix.is_empty() {
            meta_file.to_string()
        } else {
            format!("{prefix}/{meta_file}")
        };
        if let Ok(Some(raw)) = store.get(&meta_key).await
            && let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(&raw)
            && let Some(n) = parsed.get("fill_value")
        {
            if let Some(u) = n.as_u64() {
                return Some(u);
            }
            if meta.cf_unsigned
                && let Some(i) = n.as_i64()
            {
                return Some(i as u64);
            }
        }
    }
    cogzilla_raster::exact_u64_from_f64(fv)
}

fn assemble_window_data(
    window: &PixelWindow,
    cw: &ChunkWindow,
    planes: &[Option<Vec<u8>>],
    dtype: SampleType,
    fill_value: Option<f64>,
    exact_fill_i64: Option<i64>,
    exact_fill_u64: Option<u64>,
) -> Result<ZarrWindowData, ZarrError> {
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
            let fill = fv as f32;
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
            let fill = (fv as f32, 0.0_f32);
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
            let fill = (fv as f32, 0.0_f32);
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
            let fill = (fv, 0.0_f64);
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
            let fill = (fv, 0.0_f64);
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
fn is_f64_valid(v: f64, nodata: &[f64], valid_min: Option<f64>, valid_max: Option<f64>) -> bool {
    if v.is_nan() {
        return false;
    }
    if nodata.iter().any(|&nd| !nd.is_nan() && v == nd) {
        return false;
    }
    if valid_min.is_some_and(|lo| v < lo) || valid_max.is_some_and(|hi| v > hi) {
        return false;
    }
    true
}

fn compute_cf_validity(
    data: &ZarrWindowData,
    nodata_values: &[f64],
    exact_int64_nodata: Option<&ExactInt64NodataList>,
    valid_min: Option<f64>,
    valid_max: Option<f64>,
    valid: &mut [bool],
) {
    match data {
        ZarrWindowData::U8(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::I8(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::U16(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::I16(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::U32(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::I32(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::I64(vals) => {
            let exact = match exact_int64_nodata {
                Some(ExactInt64NodataList::I64(list)) => list.as_slice(),
                _ => &[],
            };
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                if exact.contains(v) {
                    *ok = false;
                } else {
                    let f = *v as f64;
                    *ok = !valid_min.is_some_and(|lo| f < lo)
                        && !valid_max.is_some_and(|hi| f > hi);
                }
            }
        }
        ZarrWindowData::U64(vals) => {
            let exact = match exact_int64_nodata {
                Some(ExactInt64NodataList::U64(list)) => list.as_slice(),
                _ => &[],
            };
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                if exact.contains(v) {
                    *ok = false;
                } else {
                    let f = *v as f64;
                    *ok = !valid_min.is_some_and(|lo| f < lo)
                        && !valid_max.is_some_and(|hi| f > hi);
                }
            }
        }
        ZarrWindowData::F32(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(f64::from(*v), nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::F64(vals) => {
            for (v, ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = is_f64_valid(*v, nodata_values, valid_min, valid_max);
            }
        }
        ZarrWindowData::ComplexF32(vals) => {
            for ((re, im), ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = re.is_finite() && im.is_finite();
            }
        }
        ZarrWindowData::ComplexF64(vals) => {
            for ((re, im), ok) in vals.iter().zip(valid.iter_mut()) {
                *ok = re.is_finite() && im.is_finite();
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
