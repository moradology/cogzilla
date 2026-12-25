//! Lightweight feature-gate shims for optional `cogzilla-kernel` (`expr-vm`, `vector`)
//! and `cogzilla-tiff` (`writer`) capabilities when built with `--no-default-features`.

#[cfg(feature = "writer")]
pub use cogzilla_tiff::geotiff::GeoTiffWriteOptions;

/// Placeholder GeoTIFF write options used when `cogzilla-tiler` is built without the `writer` feature.
#[cfg(not(feature = "writer"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GeoTiffWriteOptions {
    _private: (),
}

#[cfg(feature = "expr-vm")]
pub use crate::expr_program::ExprProgram;
#[cfg(feature = "expr-vm")]
#[allow(unreachable_pub)]
pub use cogzilla_kernel::expr_vm::Op as ExprOp;
#[cfg(feature = "expr-vm")]
pub(crate) use cogzilla_kernel::point_expr::NumexprProgram as PointProgram;

/// Numexpr exposes output source but no used-band list. Collect zero-based
/// input slots once per parsed list, leaving single-output NaN handling intact.
#[cfg(feature = "expr-vm")]
pub(crate) fn shared_point_inputs(prog: &PointProgram) -> Vec<usize> {
    let mut slots = Vec::new();
    if prog.len() > 1 {
        for output in prog.outputs() {
            crate::algorithm_math::substitute_band_tokens(output.source(), |b| {
                if let Some(i) = b.checked_sub(1) {
                    slots.push(i);
                }
                None
            });
        }
        slots.sort_unstable();
        slots.dedup();
    }
    slots
}

/// Evaluate output `part` of a point expression; `NaN` when `part` is out of range.
#[cfg(feature = "expr-vm")]
#[inline]
pub(crate) fn point_eval(prog: &PointProgram, part: usize, bands: &[f64]) -> f64 {
    prog.outputs().nth(part).map_or(f64::NAN, |o| o.eval(bands))
}

/// Each point-expression output's source with `bN` replaced by its band description.
#[cfg(feature = "expr-vm")]
pub(crate) fn point_describe(prog: &PointProgram, band_descriptions: &[String]) -> Vec<String> {
    cogzilla_kernel::point_expr::describe(prog, band_descriptions)
}
#[cfg(feature = "expr-vm")]
pub(crate) use cogzilla_kernel::{
    band_math_blocks_with_f64_scale as band_math_blocks, render_expr_vm,
};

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

    #[cfg(feature = "zonal")]
    pub fn used_bands_of(program: &cogzilla_kernel::Program) -> Vec<u16> {
        program.bands().iter().map(|b| b.number()).collect()
    }

    #[cfg(feature = "zonal")]
    pub fn wrap_all(_exprs: &[(String, cogzilla_kernel::Program)]) -> Vec<(String, Self)> {
        Vec::new()
    }

    #[cfg(feature = "zonal")]
    pub fn unwrap_all(_exprs: Vec<(String, Self)>) -> Vec<(String, cogzilla_kernel::Program)> {
        Vec::new()
    }

    pub fn compile_with_limit(_expr: &str, _max_ops: usize) -> Result<Self, String> {
        Err("band-math expressions require the `expr-vm` feature".into())
    }

    pub fn from_pointwise_ops(_ops: Vec<ExprOp>, _used_bands: Vec<u16>) -> Result<Self, String> {
        Err("band-math expressions require the `expr-vm` feature".into())
    }

    pub(crate) fn map_bands(&self, _to: impl Fn(u16) -> u16) -> Self {
        self.clone()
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

    pub fn eval_f64(&self, _bands: &[f64]) -> f64 {
        f64::NAN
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
        _scratch: &mut RowScratch<N>,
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

/// Placeholder row-evaluation scratch used without the `expr-vm` feature.
#[cfg(not(feature = "expr-vm"))]
#[derive(Debug, Clone, Default)]
pub struct RowScratch<const N: usize>;

#[cfg(not(feature = "expr-vm"))]
impl<const N: usize> RowScratch<N> {
    pub const fn new() -> Self {
        Self
    }
}

#[cfg(feature = "expr-vm")]
pub(crate) use cogzilla_kernel::expr_vm::RowScratch;

#[cfg(not(feature = "expr-vm"))]
#[derive(Debug, Clone)]
pub(crate) struct PointProgram;

#[cfg(not(feature = "expr-vm"))]
#[allow(dead_code)]
impl PointProgram {
    pub(crate) fn compile(_expr: &str, _n_bands: usize) -> Result<Self, String> {
        Err("point expressions require the `expr-vm` feature".into())
    }

    pub(crate) fn outputs(&self) -> std::iter::Empty<()> {
        std::iter::empty()
    }
}

#[cfg(not(feature = "expr-vm"))]
pub(crate) fn shared_point_inputs(_prog: &PointProgram) -> Vec<usize> {
    Vec::new()
}

#[cfg(not(feature = "expr-vm"))]
pub(crate) fn point_eval(_prog: &PointProgram, _part: usize, _bands: &[f64]) -> f64 {
    f64::NAN
}

#[cfg(not(feature = "expr-vm"))]
pub(crate) fn point_describe(_prog: &PointProgram, _band_descriptions: &[String]) -> Vec<String> {
    Vec::new()
}

#[inline]
pub(crate) fn expr_has_where(prog: &ExprProgram) -> bool {
    #[cfg(feature = "expr-vm")]
    {
        prog.ops().contains(&cogzilla_kernel::expr_vm::Op::Where)
    }
    #[cfg(not(feature = "expr-vm"))]
    {
        let _ = prog;
        false
    }
}

#[cfg(not(feature = "expr-vm"))]
#[allow(clippy::type_complexity)]
pub(crate) fn band_math_blocks(
    _prog: &ExprProgram,
    _inputs: &[(
        &[Option<&cogzilla_codec::DecodedBand>],
        Option<f64>,
        Option<(f64, f64)>,
    )],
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
pub(crate) use crate::vector::DEFAULT_CONTOUR_INCREMENT;
#[cfg(all(feature = "vector", feature = "zarr"))]
pub(crate) use crate::vector::DEFAULT_CONTOUR_MAX_SIZE;
#[cfg(feature = "vector")]
pub use crate::vector::MAX_CONTOUR_LEVELS;

#[cfg(not(feature = "vector"))]
#[allow(dead_code)]
pub const MAX_CONTOUR_LEVELS: usize = 256;
#[cfg(not(feature = "vector"))]
#[allow(dead_code)]
pub(crate) const DEFAULT_CONTOUR_INCREMENT: f64 = 35.0;
#[cfg(not(feature = "vector"))]
#[allow(dead_code)]
pub(crate) const DEFAULT_CONTOUR_MAX_SIZE: u32 = 512;
