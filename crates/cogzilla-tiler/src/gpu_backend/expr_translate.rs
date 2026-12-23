//! Expression VM / spectral index translation to GPU instructions and bbox eval.

use crate::ExprProgram;
use cogzilla_gpu::{CoalescedJob, CoalescedOutput, GpuInstr, GpuOp, GpuPixelOutput, pack_rgb_lut};
use cogzilla_kernel::expr_vm::{GPU_MAX_BANDS, GPU_MAX_OPS, Op};
use cogzilla_kernel::{BandSource, ResampleMode, SpectralExpr};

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
        if ops.len() > GPU_MAX_OPS {
            return Err(GpuExprFallback::TooManyOps {
                count: ops.len(),
                max: GPU_MAX_OPS,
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
                Op::ModPow2(c) => GpuInstr::op_f32(opcode, c.get()),
                Op::In(n) => GpuInstr::op_u32(opcode, u32::from(n.get())),
                Op::IsFinite
                | Op::IsNan
                | Op::IsInf
                | Op::Median(_)
                | Op::Std(_)
                | Op::Var(_)
                | Op::LoadStage(_) => return Err(GpuExprFallback::UnsupportedOp(op)),
                _ => GpuInstr::op(opcode),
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
        let res = if prog.used_bands.len() > GPU_MAX_BANDS {
            Err(GpuExprFallback::TooManyBands {
                count: prog.used_bands.len(),
                max: GPU_MAX_BANDS,
            })
        } else {
            let halo = prog.halo_pixels();
            if halo > 0 {
                Err(GpuExprFallback::SpatialHalo { halo_pixels: halo })
            } else {
                Self::compile_ops_to_gpu(prog.ops())
            }
        };
        if let Err(reason) = res {
            tracing::debug!(?reason, "GPU expression VM fallback to CPU");
        }
        res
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
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: &[GpuInstr],
        out: StyledOutput<'_>,
        active: usize,
    ) -> Option<(CoalescedJob, GpuPixelOutput, usize, usize)> {
        self.require(GpuEligibility::expression(instrs, srcs))?;
        let gpu_mode = self.resolve_eligible(GpuEligibility::resample_widened(
            out.style.resample,
            &coords,
        ))?;
        self.resolve_eligible(GpuEligibility::bands(srcs.len()))?;
        let out_kind =
            styled_pixel_output_for_lut(out.style.format, out.return_mask, false, out.rgb_lut)?;
        let (slab, plan, dst_w, dst_h) = self.resolve_multiband_plan(
            cache_key,
            coords,
            srcs,
            GpuOp::Expr(gpu_mode),
            1,
            bytes_per_pixel(out_kind),
            active,
        )?;
        Some((
            CoalescedJob::Expr {
                slab,
                plan,
                mode: gpu_mode,
                instrs: instrs.to_vec(),
                rescale_min: out.style.rescale_min,
                rescale_max: out.style.rescale_max,
                lut_u32: pack_rgb_lut(out.rgb_lut),
                output: out_kind.into(),
            },
            out_kind,
            dst_w,
            dst_h,
        ))
    }

    pub(super) fn prepare_bbox_instrs_f32(
        &self,
        cache_key: Option<MultiBandCacheKey>,
        coords: BboxCoordSource<'_>,
        srcs: &[BandSource<'_>],
        instrs: &[GpuInstr],
        resample: ResampleMode,
        active: usize,
    ) -> Option<CoalescedJob> {
        self.require(GpuEligibility::expression(instrs, srcs))?;
        let gpu_mode =
            self.resolve_eligible(GpuEligibility::resample_widened(resample, &coords))?;
        self.resolve_eligible(GpuEligibility::bands(srcs.len()))?;
        let op = GpuOp::Expr(gpu_mode);
        let (slab, plan, _, _) =
            self.resolve_multiband_plan(cache_key, coords, srcs, op, 1, 4, active)?;
        Some(CoalescedJob::Expr {
            slab,
            plan,
            mode: gpu_mode,
            instrs: instrs.to_vec(),
            rescale_min: 0.0,
            rescale_max: 1.0,
            lut_u32: [0u32; 256],
            output: CoalescedOutput::RawF32,
        })
    }

    /// Compile 3 `ExprProgram`s (`[R, G, B]`) into a single packed GPU instruction buffer
    /// referencing a unified deduplicated `unique_bands` slice (`<= 8` bands, `<= 256` total ops).
    pub(crate) fn compile_expr_rgb_to_gpu(
        progs: &[ExprProgram; 3],
        unique_bands: &[u16],
    ) -> Option<(Vec<GpuInstr>, [u8; 3])> {
        GpuEligibility::bands(unique_bands.len()).ok()?;
        let mut packed = Vec::new();
        let mut lens = [0u8; 3];
        let load_band_opcode = Op::LoadBand(0).wire_opcode()?;
        for (c, prog) in progs.iter().enumerate() {
            let mut instrs = GpuEligibility::expr(prog).ok()?;
            let len_u8 = u8::try_from(instrs.len()).ok()?;
            for ins in &mut instrs {
                if ins.opcode == load_band_opcode {
                    let b_1based = *prog.used_bands.get(ins.imm_u32 as usize)?;
                    let unified_slot = unique_bands.iter().position(|&b| b == b_1based)?;
                    ins.imm_u32 = unified_slot as u32;
                }
            }
            lens[c] = len_u8;
            packed.extend_from_slice(&instrs);
        }
        if packed.is_empty() || packed.len() > GPU_MAX_OPS {
            return None;
        }
        Some((packed, lens))
    }
}
