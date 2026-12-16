#![warn(missing_docs)]

//! High-level [`ZarrArray`] handle for opening Zarr v2/v3 arrays, selecting non-spatial slices
//! by positional index or exact coordinate label, and reading exact half-open [`PixelWindow`]s
//! with native stored dtypes and explicit CF interpretation.

use std::sync::Arc;

use cogzilla_raster::{PixelWindow, Sample, SampleType, SampleValue, Size};

use crate::geo::read_coord_1d_values_with_caps;
use crate::reader::{
    ChunkWindow, RawChunkPlanesRequest, read_raw_chunk_planes_with_slices_and_caps,
};
use crate::sel::{CfTimeUnits, SelDimSpec, SelMethod, resolve_sel_indices_values};
use crate::select::{ArrangedDims, arrange_dims_in_group};
use crate::store::ZarrStore;
use crate::{ArrayMeta, ZarrCaps, ZarrError, ZarrHierarchy, ZarrNode};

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
    /// Buffer of 8-bit unsigned integer samples.
    U8(Vec<u8>),
    /// Buffer of 8-bit signed integer samples.
    I8(Vec<i8>),
    /// Buffer of 16-bit unsigned integer samples.
    U16(Vec<u16>),
    /// Buffer of 16-bit signed integer samples.
    I16(Vec<i16>),
    /// Buffer of 32-bit unsigned integer samples.
    U32(Vec<u32>),
    /// Buffer of 32-bit signed integer samples.
    I32(Vec<i32>),
    /// Buffer of 64-bit unsigned integer samples.
    U64(Vec<u64>),
    /// Buffer of 64-bit signed integer samples.
    I64(Vec<i64>),
    /// Buffer of 32-bit floating-point samples.
    F32(Vec<f32>),
    /// Buffer of 64-bit floating-point samples.
    F64(Vec<f64>),
    /// Buffer of 32-bit complex (real, imaginary) components.
    ComplexF32(Vec<(f32, f32)>),
    /// Buffer of 64-bit complex (real, imaginary) components.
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
            Self::ComplexF32(v) => v
                .get(idx)
                .copied()
                .map(|(r, i)| SampleValue::ComplexF32(r, i)),
            Self::ComplexF64(v) => v
                .get(idx)
                .copied()
                .map(|(r, i)| SampleValue::ComplexF64(r, i)),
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
    /// for an array inside a Zarr group hierarchy. Reads use [`ZarrCaps::global`] unless
    /// overridden with [`Self::with_caps`].
    pub async fn open(store: &'a dyn ZarrStore, path: &str) -> Result<Self, ZarrError> {
        let hierarchy = ZarrHierarchy::open(store).await?;
        let norm_path = path.trim_matches('/').to_string();
        let mut meta = match hierarchy.array(&norm_path) {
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
        // Listing tolerates unsupported codecs. Opening a selected array must
        // surface planning errors even when there are no stored chunks.
        if meta.stage_plan.is_none() {
            meta.stage_plan = Some(crate::codecs::StagePlan::for_array(&meta, &norm_path)?);
        }
        let group = hierarchy.group(Some(parent_group_path(&norm_path))).ok();
        let dims = arrange_dims_in_group(&meta, group.as_ref())?;
        Ok(Self {
            store,
            hierarchy: Arc::new(hierarchy),
            path: norm_path,
            meta,
            dims,
            selections: Vec::new(),
            caps: ZarrCaps::global(),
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
        let coord_meta =
            self.hierarchy
                .array(&coord_path)
                .ok_or_else(|| ZarrError::InvalidSelection {
                    detail: format!(
                        "dimension {dim:?} has no sibling 1-D coordinate array at {coord_path:?}"
                    ),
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
        let data = read_window_data(
            self.store, &self.path, &self.meta, &self.dims, &pinned, &self.caps, &window,
        )
        .await?;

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
        let valid = cf_validity(&self.meta, &raw.data);
        if let Some(packing) = CfPacking::from_meta(&self.meta) {
            let scaled = scale_window_to_f64(&raw.data, &valid, packing);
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

pub(crate) async fn read_window_data(
    store: &dyn ZarrStore,
    path: &str,
    meta: &ArrayMeta,
    dims: &ArrangedDims,
    pinned: &[(usize, u64)],
    caps: &ZarrCaps,
    window: &PixelWindow,
) -> Result<ZarrWindowData, ZarrError> {
    let cw = ChunkWindow::from_pixel_window_dims(
        meta,
        dims,
        window.col_start(),
        window.row_start(),
        window.col_end(),
        window.row_end(),
    )?;
    if window.col_end() > cw.ifd_w || window.row_end() > cw.ifd_h {
        return Err(ZarrError::InvalidSelection {
            detail: format!(
                "window cols {}..{} × rows {}..{} exceeds array spatial extent {}×{}",
                window.col_start(),
                window.col_end(),
                window.row_start(),
                window.row_end(),
                cw.ifd_w,
                cw.ifd_h
            ),
        });
    }
    let planes = read_raw_chunk_planes_with_slices_and_caps(
        store,
        &RawChunkPlanesRequest {
            array_prefix: path,
            meta,
            dims,
            pinned,
            window: &cw,
            max_concurrency: 16,
            caps,
        },
    )
    .await?;
    assemble_window_data(window, &cw, &planes, meta)
}

fn parent_group_path(array_path: &str) -> &str {
    match array_path.rsplit_once('/') {
        Some((parent, _)) => parent,
        None => "",
    }
}

fn copy_window_rows(
    window: &PixelWindow,
    cw: &ChunkWindow,
    planes: &[Option<Vec<u8>>],
    elem_size: usize,
    mut on_row: impl FnMut(usize, &[u8]),
) {
    let out_w = window.width() as usize;
    let tile_w = cw.tile_w as usize;
    for gy in 0..cw.grid_h {
        let chunk_y0 = (cw.ty0 + gy) * cw.tile_h;
        let y_lo = window.row_start().max(chunk_y0);
        let y_hi =
            u64::from(window.row_end()).min(u64::from(chunk_y0) + u64::from(cw.tile_h)) as u32;
        for gx in 0..cw.grid_w {
            let Some(plane_bytes) = planes[(gy * cw.grid_w + gx) as usize].as_deref() else {
                continue;
            };
            let chunk_x0 = (cw.tx0 + gx) * cw.tile_w;
            let x_lo = window.col_start().max(chunk_x0);
            let x_hi =
                u64::from(window.col_end()).min(u64::from(chunk_x0) + u64::from(cw.tile_w)) as u32;
            let copy_cols = (x_hi - x_lo) as usize;
            let src_col = (x_lo - chunk_x0) as usize;
            let dst_col = (x_lo - window.col_start()) as usize;
            for y in y_lo..y_hi {
                let src_off = ((y - chunk_y0) as usize * tile_w + src_col) * elem_size;
                let dst_idx = (y - window.row_start()) as usize * out_w + dst_col;
                on_row(
                    dst_idx,
                    &plane_bytes[src_off..src_off + copy_cols * elem_size],
                );
            }
        }
    }
}

fn assemble_typed<T: Copy, const N: usize>(
    window: &PixelWindow,
    cw: &ChunkWindow,
    planes: &[Option<Vec<u8>>],
    total: usize,
    fill: T,
    decode: impl Fn([u8; N]) -> T,
) -> Vec<T> {
    let mut out = vec![fill; total];
    copy_window_rows(window, cw, planes, N, |dst_idx, bytes| {
        for (dst, &chunk) in out[dst_idx..].iter_mut().zip(bytes.as_chunks::<N>().0) {
            *dst = decode(chunk);
        }
    });
    out
}

fn assemble_window_data(
    window: &PixelWindow,
    cw: &ChunkWindow,
    planes: &[Option<Vec<u8>>],
    meta: &ArrayMeta,
) -> Result<ZarrWindowData, ZarrError> {
    let dtype = meta.dtype;
    let fv = meta.fill_value.unwrap_or(0.0);
    let complex_fill = meta.storage_fill_complex().unwrap_or((fv, 0.0));
    let out_w = window.width() as usize;
    let out_h = window.height() as usize;
    let total = out_w
        .checked_mul(out_h)
        .ok_or_else(|| ZarrError::InvalidSelection {
            detail: format!("window pixel count overflows usize ({out_w}×{out_h})"),
        })?;

    Ok(match dtype {
        SampleType::Bool | SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint8 => {
            let mut out = vec![fv as u8; total];
            copy_window_rows(window, cw, planes, 1, |dst_idx, bytes| {
                out[dst_idx..dst_idx + bytes.len()].copy_from_slice(bytes);
            });
            ZarrWindowData::U8(out)
        }
        SampleType::Int8 => ZarrWindowData::I8(assemble_typed(
            window,
            cw,
            planes,
            total,
            fv as i8,
            |[b]| b as i8,
        )),
        SampleType::Uint12 | SampleType::Uint16 => ZarrWindowData::U16(assemble_typed(
            window,
            cw,
            planes,
            total,
            fv as u16,
            u16::from_ne_bytes,
        )),
        SampleType::Int16 => ZarrWindowData::I16(assemble_typed(
            window,
            cw,
            planes,
            total,
            fv as i16,
            i16::from_ne_bytes,
        )),
        SampleType::Uint32 => ZarrWindowData::U32(assemble_typed(
            window,
            cw,
            planes,
            total,
            fv as u32,
            u32::from_ne_bytes,
        )),
        SampleType::Int32 => ZarrWindowData::I32(assemble_typed(
            window,
            cw,
            planes,
            total,
            fv as i32,
            i32::from_ne_bytes,
        )),
        SampleType::Uint64 => {
            let fill = meta.storage_fill_u64().unwrap_or(fv as u64);
            ZarrWindowData::U64(assemble_typed(
                window,
                cw,
                planes,
                total,
                fill,
                u64::from_ne_bytes,
            ))
        }
        SampleType::Int64 => {
            let fill = meta.storage_fill_i64().unwrap_or(fv as i64);
            ZarrWindowData::I64(assemble_typed(
                window,
                cw,
                planes,
                total,
                fill,
                i64::from_ne_bytes,
            ))
        }
        SampleType::Float16 => ZarrWindowData::F32(assemble_typed(
            window,
            cw,
            planes,
            total,
            crate::packed_f16(fv).to_f32(),
            |b| half::f16::from_ne_bytes(b).to_f32(),
        )),
        SampleType::Float32 => ZarrWindowData::F32(assemble_typed(
            window,
            cw,
            planes,
            total,
            fv as f32,
            f32::from_ne_bytes,
        )),
        SampleType::Float64 => ZarrWindowData::F64(assemble_typed(
            window,
            cw,
            planes,
            total,
            fv,
            f64::from_ne_bytes,
        )),
        SampleType::CInt16 => ZarrWindowData::ComplexF32(assemble_typed(
            window,
            cw,
            planes,
            total,
            (complex_fill.0 as f32, complex_fill.1 as f32),
            |c: [u8; 4]| {
                (
                    f32::from(i16::from_ne_bytes([c[0], c[1]])),
                    f32::from(i16::from_ne_bytes([c[2], c[3]])),
                )
            },
        )),
        SampleType::CFloat32 => ZarrWindowData::ComplexF32(assemble_typed(
            window,
            cw,
            planes,
            total,
            (complex_fill.0 as f32, complex_fill.1 as f32),
            |c: [u8; 8]| {
                (
                    f32::from_ne_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
                )
            },
        )),
        SampleType::CInt32 => ZarrWindowData::ComplexF64(assemble_typed(
            window,
            cw,
            planes,
            total,
            complex_fill,
            |c: [u8; 8]| {
                (
                    f64::from(i32::from_ne_bytes([c[0], c[1], c[2], c[3]])),
                    f64::from(i32::from_ne_bytes([c[4], c[5], c[6], c[7]])),
                )
            },
        )),
        SampleType::CFloat64 => ZarrWindowData::ComplexF64(assemble_typed(
            window,
            cw,
            planes,
            total,
            complex_fill,
            |c: [u8; 16]| {
                (
                    f64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                    f64::from_ne_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]),
                )
            },
        )),
    })
}

pub(crate) fn cf_validity(meta: &ArrayMeta, data: &ZarrWindowData) -> Vec<bool> {
    use crate::validity::PackedValidity as P;
    use ZarrWindowData as D;
    let validity = P::from_meta(meta, None);
    match (&validity, data) {
        (P::U8(r), D::U8(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::I8(r), D::I8(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::U16(r), D::U16(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::I16(r), D::I16(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::U32(r), D::U32(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::I32(r), D::I32(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::U64(r), D::U64(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::I64(r), D::I64(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::F64(r), D::F64(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::F16(r) | P::F32(r), D::F32(v)) => v.iter().map(|&x| r.accepts(x)).collect(),
        (P::CInt16(r) | P::CFloat32(r), D::ComplexF32(v)) => {
            v.iter().map(|&x| r.accepts(x)).collect()
        }
        (P::CInt32(r) | P::CFloat64(r), D::ComplexF64(v)) => {
            v.iter().map(|&x| r.accepts(x)).collect()
        }
        _ => unreachable!("window buffer must match its packed dtype"),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CfPacking {
    scale: f64,
    offset: f64,
    integers: Option<(i128, i128)>,
}

impl CfPacking {
    pub(crate) const IDENTITY: Self = Self {
        scale: 1.0,
        offset: 0.0,
        integers: Some((1, 0)),
    };

    pub(crate) fn from_meta(meta: &ArrayMeta) -> Option<Self> {
        let (scale, offset) = meta.scale_offset_f64()?;
        let integer = |name, f: f64| {
            let val = crate::cf_scalar(meta.attributes.get(name));
            val.and_then(|v| {
                v.as_i64()
                    .map(i128::from)
                    .or_else(|| v.as_u64().map(i128::from))
            })
            .or_else(|| {
                (f.fract() == 0.0 && f >= i128::MIN as f64 && f < -(i128::MIN as f64))
                    .then_some(f as i128)
            })
        };
        Some(Self {
            scale,
            offset,
            integers: integer("scale_factor", scale).zip(integer("add_offset", offset)),
        })
    }

    pub(crate) fn unpack_int(self, value: i128) -> f64 {
        if let Some((s, o)) = self.integers
            && let Some(n) = value.checked_mul(s).and_then(|n| n.checked_add(o))
        {
            return n as f64;
        }
        cogzilla_raster::unpack_int_f64(value, self.scale, self.offset)
    }

    pub(crate) fn unpack(self, value: f64) -> f64 {
        value * self.scale + self.offset
    }
}

fn scale_slice<T: Copy>(vals: &[T], valid: &[bool], unpack: impl Fn(T) -> f64) -> Vec<f64> {
    vals.iter()
        .zip(valid)
        .map(|(&x, &ok)| if ok { unpack(x) } else { f64::NAN })
        .collect()
}

pub(crate) fn scale_window_to_f64(data: &ZarrWindowData, valid: &[bool], p: CfPacking) -> Vec<f64> {
    match data {
        ZarrWindowData::U8(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::I8(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::U16(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::I16(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::U32(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::I32(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::U64(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::I64(v) => scale_slice(v, valid, |x| p.unpack_int(i128::from(x))),
        ZarrWindowData::F32(v) => scale_slice(v, valid, |x| p.unpack(f64::from(x))),
        ZarrWindowData::F64(v) => scale_slice(v, valid, |x| p.unpack(x)),
        ZarrWindowData::ComplexF32(v) => scale_slice(v, valid, |(r, i)| {
            p.unpack(f64::from(r).hypot(f64::from(i)))
        }),
        ZarrWindowData::ComplexF64(v) => scale_slice(v, valid, |(r, i)| p.unpack(r.hypot(i))),
    }
}

#[cfg(test)]
mod tests;
