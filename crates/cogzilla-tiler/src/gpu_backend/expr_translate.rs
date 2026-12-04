//! Expression VM / spectral index translation to GPU instructions and bbox eval.


use bytes::Bytes;
use cogzilla_gpu::{
    CoalescedJob, CoalescedOutput, GpuColorFormula, GpuInstr, GpuPixelOutput,
    MultiBandSlabKey, pack_rgb_lut,
};
use cogzilla_kernel::expr_vm::Op;
use cogzilla_kernel::{
    BandSource, ColorFormula, ExprProgram, ResampleMode, SpectralExpr,
};

use super::*;

impl GpuBackend {
    /// Translate a slice of `cogzilla-kernel::expr_vm::Op` into GPU WGSL VM bytecode.
    /// Returns a structured [`GpuExprFallback`] reason if the program cannot run on GPU
    /// (e.g. unsupported op like `Median(n)` or `IsFinite`, or >256 ops), causing seamless
    /// CPU fallback.
    pub(crate) fn compile_ops_to_gpu(ops: &[Op]) -> Result<Vec<GpuInstr>, GpuExprFallback> {
        if ops.is_empty() {
            return Err(GpuExprFallback::EmptyProgram);
        }
        if ops.len() > 256 {
            return Err(GpuExprFallback::TooManyOps {
                count: ops.len(),
                max: 256,
            });
        }
        let mut out = Vec::with_capacity(ops.len());
        for &op in ops {
            let Some(opcode) = op.wire_opcode() else {
                return Err(GpuExprFallback::UnsupportedOp(op));
            };
            let ins = match op {
                Op::PushConst(v) => GpuInstr::push_const(v),
                Op::LoadBand(slot) => GpuInstr::load_band(slot as u32),
                Op::ModPow2(c) => GpuInstr::op_f32(opcode, c),
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Div
                | Op::Pow
                | Op::Neg
                | Op::Log10
                | Op::Ln
                | Op::Log2
                | Op::Db
                | Op::Exp
                | Op::Sqrt
                | Op::Abs
                | Op::Sin
                | Op::Cos
                | Op::Tan
                | Op::Min
                | Op::Max
                | Op::Clip
                | Op::Lt
                | Op::Le
                | Op::Gt
                | Op::Ge
                | Op::Eq
                | Op::Ne
                | Op::Where
                | Op::Ceil
                | Op::Floor
                | Op::Round
                | Op::Mod
                | Op::BitAnd
                | Op::BitOr
                | Op::BitNot
                | Op::Log1p
                | Op::Expm1
                | Op::Sign
                | Op::Arcsin
                | Op::Arccos
                | Op::Arctan
                | Op::Arctan2
                | Op::Sinh
                | Op::Cosh
                | Op::Tanh
                | Op::Trunc
                | Op::BitXor
                | Op::BitNotInt
                | Op::Shl
                | Op::Shr
                | Op::Bit => GpuInstr::op(opcode),
                Op::In(n) => GpuInstr::op_u32(opcode, n as u32),
                Op::IsFinite
                | Op::IsNan
                | Op::IsInf
                | Op::Median(_)
                | Op::Std(_)
                | Op::Var(_)
                | Op::LoadStage(_) => return Err(GpuExprFallback::UnsupportedOp(op)),
            };
            out.push(ins);
        }
        Ok(out)
    }

    /// Translate a compiled `cogzilla-kernel::ExprProgram` into GPU WGSL VM bytecode,
    /// returning a structured [`GpuExprFallback`] reason (and logging it at `debug` level)
    /// when CPU evaluation is required.
    pub(crate) fn compile_expr_to_gpu(
        prog: &ExprProgram,
    ) -> Result<Vec<GpuInstr>, GpuExprFallback> {
        let res = if prog.used_bands.len() > 8 {
            Err(GpuExprFallback::TooManyBands {
                count: prog.used_bands.len(),
                max: 8,
            })
        } else {
            let halo = prog.halo_pixels();
            if halo > 0 {
                Err(GpuExprFallback::SpatialHalo { halo_pixels: halo })
            } else {
                Self::compile_ops_to_gpu(&prog.ops)
            }
        };
        if let Err(reason) = res {
            tracing::debug!(?reason, "GPU expression VM fallback to CPU");
        }
        res
    }

    pub(super) fn translate_color_formula(cf: Option<&ColorFormula>) -> Option<GpuColorFormula> {
        match cf {
            None => Some(GpuColorFormula {
                rgb_lut: None,
                saturation: None,
            }),
            Some(formula) => {
                let (lut_opt, saturation) = formula.as_lut_then_saturation()?;
                let rgb_lut = lut_opt.map(|(r, g, b)| GpuColorFormula::pack_rgb_luts(r, g, b));
                Some(GpuColorFormula {
                    rgb_lut,
                    saturation,
                })
            }
        }
    }

    /// Compile a built-in `SpectralExpr` (`Db`, `NormalizedDiff`, `Savi`, `Ratio`, `Diff`, `Evi`)
    /// directly into GPU VM bytecode via `SpectralExpr::to_ops()` (single source of truth).
    pub(crate) fn compile_spectral_to_gpu(expr: SpectralExpr) -> Option<Vec<GpuInstr>> {
        match Self::compile_ops_to_gpu(expr.to_ops()?) {
            Ok(instrs) => Some(instrs),
            Err(reason) => {
                tracing::debug!(?reason, ?expr, "GPU spectral expression fallback to CPU");
                None
            }
        }
    }

    pub(super) fn prepare_bbox_instrs(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: &[GpuInstr],
        out: StyledOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        let gpu_mode = map_resample_on_widened(out.style.resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || srcs.is_empty() || srcs.len() > 8 {
            return None;
        }
        let out_kind = styled_pixel_output_for_lut(out.style.format, out.return_mask, false, out.rgb_lut)?;
        let readback_bytes = match out_kind {
            GpuPixelOutput::IndexedU8 => dst_w * dst_h,
            GpuPixelOutput::Rgba8 => dst_w * dst_h * 4,
        };
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            PolicyGate {
                op: gpu_mode.to_policy_op(),
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes,
                active,
            },
        )?;
        let lut_u32 = pack_rgb_lut(out.rgb_lut);
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        Some((
            CoalescedJob::Expr {
                slab,
                plan,
                mode: gpu_mode,
                instrs: instrs.to_vec(),
                rescale_min: out.style.rescale_min,
                rescale_max: out.style.rescale_max,
                lut_u32,
                output: out_kind.into(),
            },
            out_kind,
            dst_w,
            dst_h,
        ))
    }

    /// Built-in `SpectralExpr` GPU render with an explicit 256-entry RGB LUT.
    pub(super) fn try_render_bbox_spectral_with_lut(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        expr: SpectralExpr,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        let instrs = Self::compile_spectral_to_gpu(expr)?;
        self.try_render_bbox_instrs(cache_key, coords, srcs, &instrs, out)
    }

    /// Attempt GPU-accelerated built-in `SpectralExpr` raw `f32` rendering for `.npy`, `.tif`,
    /// `.f32`, and multi-scene mosaic routes.
    pub(super) fn try_render_bbox_spectral_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        expr: SpectralExpr,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let instrs = Self::compile_spectral_to_gpu(expr)?;
        self.try_render_bbox_instrs_f32(cache_key, coords, srcs, &instrs, resample)
    }

    /// Multi-band `ExprProgram` GPU render with an explicit 256-entry RGB LUT.
    pub(super) fn try_render_bbox_expr_with_lut(
        &self,
        coords: BboxCoordSource<'_>,
        expr: ExprBands<'_>,
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        let instrs = Self::compile_expr_to_gpu(expr.prog).ok()?;
        self.try_render_bbox_instrs(expr.cache_key, coords, expr.srcs, &instrs, out)
    }

    pub(super) fn try_render_bbox_instrs(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: &[GpuInstr],
        out: StyledOutput<'_>,
    ) -> Option<Bytes> {
        let (active, _guard) = self.enter_in_flight();
        let (job, out_kind, dst_w, dst_h) =
            self.prepare_bbox_instrs(cache_key, coords, srcs, instrs, out, active)?;
        self.submit_styled(job, out_kind, (dst_w, dst_h), out)
    }

    /// Attempt GPU-accelerated raw `f32` multi-band `ExprProgram` evaluation for `.npy`, `.tif`,
    /// `.f32`, and mosaic routes (reusing `multi_slab_cache`).
    pub(super) fn try_render_bbox_expr_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        prog: &ExprProgram,
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let instrs = Self::compile_expr_to_gpu(prog).ok()?;
        self.try_render_bbox_instrs_f32(cache_key, coords, srcs, &instrs, resample)
    }

    pub(super) fn try_render_bbox_instrs_f32(
        &self,
        cache_key: Option<MultiBandSlabKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: &[GpuInstr],
        resample: ResampleMode,
    ) -> Option<Bytes> {
        let gpu_mode = map_resample_on_widened(resample, &coords)?;
        let (dst_w, dst_h, coord_upload_bytes) = coords.dims_and_upload_bytes()?;
        if dst_w == 0 || dst_h == 0 || srcs.is_empty() || srcs.len() > 8 {
            return None;
        }
        let (active, _guard) = self.enter_in_flight();
        let (slab, base_col, base_row) = self.gate_and_resolve_multiband(
            cache_key,
            srcs,
            PolicyGate {
                op: gpu_mode.to_policy_op(),
                dst_pixels: dst_w * dst_h,
                coord_upload_bytes,
                readback_bytes: dst_w * dst_h * 4,
                active,
            },
        )?;
        let plan = to_owned_plan(coords, base_col as f32, base_row as f32);
        let raw = self
            .coalescer
            .submit(CoalescedJob::Expr {
                slab,
                plan,
                mode: gpu_mode,
                instrs: instrs.to_vec(),
                rescale_min: 0.0,
                rescale_max: 1.0,
                lut_u32: [0u32; 256],
                output: CoalescedOutput::RawF32,
            })
            .ok()?;
        Some(Bytes::from(raw))
    }


    /// Compile 3 `ExprProgram`s (`[R, G, B]`) into a single packed GPU instruction buffer
    /// referencing a unified deduplicated `unique_bands` slice (`<= 8` bands, `<= 256` total ops).
    pub(crate) fn compile_expr_rgb_to_gpu(
        progs: &[ExprProgram; 3],
        unique_bands: &[u16],
    ) -> Option<(Vec<GpuInstr>, [u8; 3])> {
        if unique_bands.is_empty() || unique_bands.len() > 8 {
            return None;
        }
        let mut packed = Vec::new();
        let mut lens = [0u8; 3];
        for (c, prog) in progs.iter().enumerate() {
            let mut instrs = Self::compile_expr_to_gpu(prog).ok()?;
            if instrs.len() > 255 {
                return None;
            }
            for ins in &mut instrs {
                if ins.opcode == 1 {
                    let b_1based = *prog.used_bands.get(ins.imm_u32 as usize)?;
                    let unified_slot = unique_bands.iter().position(|&b| b == b_1based)?;
                    ins.imm_u32 = unified_slot as u32;
                }
            }
            lens[c] = instrs.len() as u8;
            packed.extend_from_slice(&instrs);
        }
        if packed.is_empty() || packed.len() > 256 {
            return None;
        }
        Some((packed, lens))
    }

}
