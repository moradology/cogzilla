//! Lightweight feature-gate shims for optional `cogzilla-kernel` (`expr-vm`, `vector`)
//! and `cogzilla-tiff` (`writer`) capabilities when built with `--no-default-features`.

#[cfg(feature = "writer")]
pub use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

/// Placeholder GeoTIFF write options used when `cogzilla-tiler` is built without the `writer` feature.
#[cfg(not(feature = "writer"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GeoTiffWriteOptions;

#[cfg(feature = "expr-vm")]
pub use cogzilla_kernel::ExprProgram;
#[cfg(feature = "expr-vm")]
#[allow(unreachable_pub)]
pub use cogzilla_kernel::expr_vm::Op as ExprOp;
#[cfg(feature = "expr-vm")]
pub(crate) use cogzilla_kernel::point_expr::Program as PointProgram;
#[cfg(feature = "expr-vm")]
pub(crate) use cogzilla_kernel::{band_math_blocks, render_expr_vm};

/// Stub expression program used when `cogzilla-tiler` is built without the `expr-vm` feature.
/// All compilation entry points return an error explaining that `expr-vm` is disabled.
#[cfg(not(feature = "expr-vm"))]
#[derive(Debug, Clone)]
pub struct ExprProgram {
    pub used_bands: Vec<u16>,
}

#[cfg(not(feature = "expr-vm"))]
#[allow(dead_code)]
impl ExprProgram {
    pub const MAX_OPS: usize = 64;

    pub fn compile(_expr: &str) -> Result<Self, String> {
        Err("band-math expressions require the `expr-vm` feature".into())
    }

    pub fn compile_with_limit(_expr: &str, _max_ops: usize) -> Result<Self, String> {
        Err("band-math expressions require the `expr-vm` feature".into())
    }

    pub fn halo_pixels(&self) -> usize {
        0
    }

    pub fn op_count(&self) -> usize {
        0
    }

    pub fn eval(&self, _bands: &[f32]) -> f32 {
        f32::NAN
    }

    pub fn eval_by_band(&self, _bands: &[f32]) -> f32 {
        f32::NAN
    }

    pub fn eval_row<const N: usize>(&self, _bands: &[[f32; N]], out: &mut [f32; N]) {
        out.fill(f32::NAN);
    }

    pub fn eval_plane_with_halo(
        &self,
        _planes: &[&[f32]],
        _width: usize,
        _height: usize,
        out: &mut [f32],
    ) {
        out.fill(f32::NAN);
    }

    pub fn observes_nan(&self) -> bool {
        false
    }

    pub fn contains_where(&self) -> bool {
        false
    }

    pub fn eval_row_with_scratch<const N: usize>(
        &self,
        _bands: &[[f32; N]],
        _scratch: &mut Vec<[f32; N]>,
        out: &mut [f32; N],
    ) {
        out.fill(f32::NAN);
    }

    pub fn first_spatial_op_name(&self) -> Option<&'static str> {
        None
    }
}

#[cfg(not(feature = "expr-vm"))]
#[allow(unreachable_pub)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprOp {}

#[cfg(not(feature = "expr-vm"))]
#[derive(Debug, Clone)]
pub(crate) struct PointProgram;

#[cfg(not(feature = "expr-vm"))]
#[allow(dead_code)]
impl PointProgram {
    pub(crate) fn parse(_expr: &str, _n_bands: usize) -> Result<Self, String> {
        Err("point expressions require the `expr-vm` feature".into())
    }

    pub(crate) fn len(&self) -> usize {
        0
    }

    pub(crate) fn is_empty(&self) -> bool {
        true
    }

    pub(crate) fn eval(&self, _part: usize, _bands: &[f64]) -> f64 {
        f64::NAN
    }

    pub(crate) fn describe(&self, _band_descriptions: &[String]) -> Vec<String> {
        Vec::new()
    }
}

#[inline]
pub(crate) fn expr_has_where(prog: &ExprProgram) -> bool {
    #[cfg(feature = "expr-vm")]
    {
        prog.ops.contains(&cogzilla_kernel::expr_vm::Op::Where)
    }
    #[cfg(not(feature = "expr-vm"))]
    {
        let _ = prog;
        false
    }
}

#[cfg(not(feature = "expr-vm"))]
pub(crate) fn band_math_blocks(
    _prog: &ExprProgram,
    _inputs: &[(&[Option<&cogzilla_codec::DecodedBand>], Option<f64>, Option<(f32, f32)>)],
) -> Vec<Option<cogzilla_codec::DecodedBand>> {
    Vec::new()
}

#[cfg(not(feature = "expr-vm"))]
pub(crate) fn render_expr_vm<const N: usize>(
    _plan: &cogzilla_proj::CoordPlan<N>,
    _srcs: &[cogzilla_kernel::BandSource<'_>],
    _prog: &ExprProgram,
    style: &cogzilla_kernel::SingleBandStyle,
    _ifd_dims: (u32, u32),
) -> bytes::Bytes {
    cogzilla_kernel::empty_tile_bytes(N as u32, style.format, 1)
}

#[cfg(feature = "vector")]
pub use crate::vector::MAX_CONTOUR_LEVELS;
#[cfg(feature = "vector")]
pub(crate) use crate::vector::{DEFAULT_CONTOUR_INCREMENT, DEFAULT_CONTOUR_MAX_SIZE};

#[cfg(not(feature = "vector"))]
#[allow(dead_code)]
pub const MAX_CONTOUR_LEVELS: usize = 256;
#[cfg(not(feature = "vector"))]
#[allow(dead_code)]
pub(crate) const DEFAULT_CONTOUR_INCREMENT: f64 = 35.0;
#[cfg(not(feature = "vector"))]
#[allow(dead_code)]
pub(crate) const DEFAULT_CONTOUR_MAX_SIZE: u32 = 512;
