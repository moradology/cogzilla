//! Compiled band-math expressions as the tiler uses them.
//!
//! [`ExprProgram`] wraps a [`cogzilla_kernel::Program`] (point-wise or spatial) together with the
//! 1-based band numbers it reads, and exposes the small query/evaluation surface the render,
//! statistics and GPU paths share. It dereferences to [`Program`], so it can be passed straight to
//! kernel entry points such as `render_expr_vm` and `band_math_blocks`.

use std::ops::Deref;

use cogzilla_kernel::expr_vm::{Band, CompileOptions, Op, PointwiseProgram, Program, RowScratch};

/// A compiled band-math expression plus the bands it reads.
#[derive(Debug, Clone, PartialEq)]
pub struct ExprProgram {
    program: Program,
    /// Unique 1-based band numbers referenced by the expression, in slot order
    /// (`LoadBand(i)` reads `used_bands[i]`).
    pub used_bands: Vec<u16>,
}

impl ExprProgram {
    /// Default op budget for one expression.
    pub const MAX_OPS: usize = CompileOptions::DEFAULT_MAX_OPS;

    /// Maximum total spatial halo, in pixels.
    pub const MAX_HALO_PX: usize = Program::MAX_HALO;

    /// Compile a tile-dialect expression with the default op budget ([`Self::MAX_OPS`]).
    pub fn compile(expr: &str) -> Result<Self, String> {
        Self::compile_with_limit(expr, Self::MAX_OPS)
    }

    /// [`Self::compile`] with room for `max_ops` ops (band math built from several expressions).
    pub fn compile_with_limit(expr: &str, max_ops: usize) -> Result<Self, String> {
        Program::compile_with(expr, &CompileOptions::new().with_max_ops(max_ops))
            .map(Self::from)
            .map_err(|e| e.to_string())
    }

    /// Validate hand-built point-wise bytecode reading the 1-based `used_bands` (slot order).
    pub fn from_pointwise_ops(ops: Vec<Op>, used_bands: Vec<u16>) -> Result<Self, String> {
        let bands = used_bands
            .iter()
            .map(|&n| {
                Band::new(n).ok_or_else(|| format!("invalid band number {n} (bands are 1-based)"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        PointwiseProgram::from_ops(ops, bands)
            .map(|p| Self::from(Program::Pointwise(p)))
            .map_err(|e| e.to_string())
    }

    /// This program with each band it reads replaced by `to(band)`. A spatial program is unchanged.
    #[cfg(feature = "mosaic")]
    pub(crate) fn map_bands(&self, to: impl Fn(u16) -> u16) -> Self {
        let bands = self.used_bands.iter().map(|&b| to(b)).collect();
        self.pointwise()
            .and_then(|p| Self::from_pointwise_ops(p.ops().to_vec(), bands).ok())
            .unwrap_or_else(|| self.clone())
    }

    /// The compiled program.
    pub fn program(&self) -> &Program {
        &self.program
    }

    /// Consume this wrapper, returning the compiled program.
    pub fn into_program(self) -> Program {
        self.program
    }

    /// The point-wise program, or `None` for a program with spatial operators.
    pub fn pointwise(&self) -> Option<&PointwiseProgram> {
        match &self.program {
            Program::Pointwise(p) => Some(p),
            _ => None,
        }
    }

    /// Root bytecode of a point-wise program; empty for a spatial program.
    pub fn ops(&self) -> &[Op] {
        self.pointwise().map_or(&[], PointwiseProgram::ops)
    }

    /// Border (pixels) input planes need around the output; `0` for point-wise programs.
    pub fn halo_pixels(&self) -> usize {
        self.program.halo()
    }

    /// Whether the root expression or any spatial stage uses `where`.
    pub fn contains_where(&self) -> bool {
        self.program.any_op(|op| matches!(op, Op::Where))
    }

    /// Whether the program can see past `NaN` (nodata) inputs, so callers must not pre-mask
    /// nodata pixels (the complement of [`Program::nan_strict`]).
    pub fn observes_nan(&self) -> bool {
        !self.program.nan_strict()
    }

    /// Name of the first spatial operator, for diagnostics; `None` for point-wise programs.
    pub fn first_spatial_op_name(&self) -> Option<&'static str> {
        match &self.program {
            Program::Spatial(s) => s.spatial_ops().next().map(|op| op.name()),
            _ => None,
        }
    }

    /// Evaluate one pixel from slot-ordered band values; `NaN` for spatial programs.
    #[inline]
    pub fn eval(&self, slots: &[f32]) -> f32 {
        self.pointwise().map_or(f32::NAN, |p| p.eval(slots))
    }

    /// [`Self::eval`] in `f64`.
    #[inline]
    pub fn eval_f64(&self, slots: &[f64]) -> f64 {
        self.pointwise().map_or(f64::NAN, |p| p.eval_f64(slots))
    }

    /// Evaluate one pixel from values indexed by 1-based band number (`bands_1based[n - 1]`).
    #[inline]
    pub fn eval_by_band(&self, bands_1based: &[f32]) -> f32 {
        self.pointwise()
            .map_or(f32::NAN, |p| p.eval_by_band_number(bands_1based))
    }

    /// Evaluate `N` contiguous pixels, one row per band slot; all `NaN` for spatial programs.
    pub fn eval_row_with_scratch<const N: usize>(
        &self,
        rows: &[[f32; N]],
        scratch: &mut RowScratch<N>,
        out: &mut [f32; N],
    ) {
        match self.pointwise() {
            Some(p) => p.eval_row(rows, scratch, out),
            None => out.fill(f32::NAN),
        }
    }

    /// Evaluate over padded `full_w x full_h` band planes (slot order), writing the
    /// `(full_w - 2*halo) x (full_h - 2*halo)` interior into `out`. Mis-sized inputs leave `out`
    /// filled with `NaN`.
    pub fn eval_plane_with_halo(
        &self,
        planes: &[&[f32]],
        full_w: usize,
        full_h: usize,
        out: &mut [f32],
    ) {
        let res = self.program.eval_plane(
            planes,
            cogzilla_kernel::expr_vm::PlaneSize::new(full_w, full_h),
            out,
        );
        debug_assert!(res.is_ok(), "ExprProgram::eval_plane_with_halo: {res:?}");
        if res.is_err() {
            out.fill(f32::NAN);
        }
    }
}

impl From<Program> for ExprProgram {
    fn from(program: Program) -> Self {
        let used_bands = Self::used_bands_of(&program);
        Self {
            program,
            used_bands,
        }
    }
}

impl ExprProgram {
    /// The 1-based band numbers `program` reads, as [`Self::used_bands`] would hold them.
    pub fn used_bands_of(program: &Program) -> Vec<u16> {
        program.bands().iter().map(|b| b.number()).collect()
    }

    /// Wrap `(description, Program)` pairs, as `cogzilla_zonal::StatsOptions::expressions`
    /// holds them.
    pub fn wrap_all(exprs: &[(String, Program)]) -> Vec<(String, Self)> {
        exprs
            .iter()
            .map(|(d, p)| (d.clone(), Self::from(p.clone())))
            .collect()
    }

    /// Unwrap into `(description, Program)` pairs for `cogzilla_zonal::StatsOptions`.
    pub fn unwrap_all(exprs: Vec<(String, Self)>) -> Vec<(String, Program)> {
        exprs.into_iter().map(|(d, p)| (d, p.program)).collect()
    }
}

impl From<ExprProgram> for Program {
    fn from(p: ExprProgram) -> Self {
        p.program
    }
}

impl Deref for ExprProgram {
    type Target = Program;

    fn deref(&self) -> &Program {
        &self.program
    }
}

impl AsRef<Program> for ExprProgram {
    fn as_ref(&self) -> &Program {
        &self.program
    }
}
