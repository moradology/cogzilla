use bytemuck::{Pod, Zeroable};

use crate::context::GpuError;

/// Maximum distinct band slots supported by the GPU WGSL expression VM.
/// Pinned against `cogzilla_kernel::expr_vm::GPU_MAX_BANDS` and `common_expr_vm.wgsl` by unit tests.
pub const GPU_MAX_BANDS: usize = 8;

/// Hard instruction budget supported by the GPU WGSL expression VM (single or packed RGB).
/// Pinned against `cogzilla_kernel::expr_vm::GPU_MAX_OPS` by unit tests.
pub const GPU_MAX_OPS: usize = 256;

/// GPU-resident stacked multi-band `f32` slab (`num_bands` contiguous `height * stride` planes).
pub struct GpuMultiBandSlab {
    pub(crate) buffer: wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub band_stride: u32,
    pub num_bands: u32,
}

impl std::fmt::Debug for GpuMultiBandSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMultiBandSlab")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("band_stride", &self.band_stride)
            .field("num_bands", &self.num_bands)
            .finish_non_exhaustive()
    }
}

impl GpuMultiBandSlab {
    /// Allocate a `STORAGE` buffer with `mapped_at_creation: true` and invoke `fill` directly
    /// on the mapped `&mut [f32]` slice (`num_bands * band_stride` floats) — eliminating all
    /// intermediate CPU `Vec<f32>` allocations and extra copies, with no renderer mutex lock.
    pub fn from_mapped_fill<F>(
        device: &wgpu::Device,
        num_bands: usize,
        width: u32,
        height: u32,
        stride: u32,
        fill: F,
    ) -> Result<Self, GpuError>
    where
        F: FnOnce(&mut [f32]) -> Result<(), GpuError>,
    {
        if num_bands == 0 || num_bands > GPU_MAX_BANDS || width == 0 || height == 0 || stride < width {
            return Err(GpuError::InvalidDimensions(format!(
                "invalid multi-band slab: bands={num_bands}, {width}x{height} stride={stride}"
            )));
        }
        let band_stride = (height as usize)
            .checked_mul(stride as usize)
            .ok_or_else(|| GpuError::InvalidDimensions("band_stride overflow".into()))?;
        let total_elems = band_stride
            .checked_mul(num_bands)
            .ok_or_else(|| GpuError::InvalidDimensions("total_elems overflow".into()))?;
        let buffer = crate::wgpu_util::create_mapped_f32_storage(
            device,
            "cogzilla-multiband-slab",
            total_elems,
            fill,
        )?;
        Ok(Self {
            buffer,
            width,
            height,
            stride,
            band_stride: band_stride as u32,
            num_bands: num_bands as u32,
        })
    }

    /// Upload 1..=8 co-registered `f32` bands into a stacked GPU-resident `GpuMultiBandSlab`.
    pub fn upload_bands(
        device: &wgpu::Device,
        bands: &[&[f32]],
        width: u32,
        height: u32,
        stride: u32,
    ) -> Result<Self, GpuError> {
        let band_stride = (height as usize)
            .checked_mul(stride as usize)
            .ok_or_else(|| GpuError::InvalidDimensions("band_stride overflow".into()))?;
        for b in bands {
            if b.len() < band_stride {
                return Err(GpuError::InvalidDimensions(format!(
                    "band slice len {} < {band_stride}",
                    b.len()
                )));
            }
        }
        Self::from_mapped_fill(device, bands.len(), width, height, stride, |dst| {
            for (b, plane_dst) in bands.iter().zip(dst.chunks_exact_mut(band_stride)) {
                plane_dst.copy_from_slice(&b[..band_stride]);
            }
            Ok(())
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuInstr {
    pub opcode: u32,
    pub imm_u32: u32,
    pub imm_f32: f32,
    pub _pad: u32,
}

impl GpuInstr {
    pub const fn push_const(v: f32) -> Self {
        Self { opcode: 0, imm_u32: 0, imm_f32: v, _pad: 0 }
    }
    pub const fn load_band(slot: u32) -> Self {
        Self { opcode: 1, imm_u32: slot, imm_f32: 0.0, _pad: 0 }
    }
    pub const fn op(opcode: u32) -> Self {
        Self { opcode, imm_u32: 0, imm_f32: 0.0, _pad: 0 }
    }
    pub const fn op_u32(opcode: u32, imm_u32: u32) -> Self {
        Self { opcode, imm_u32, imm_f32: 0.0, _pad: 0 }
    }
    pub const fn op_f32(opcode: u32, imm_f32: f32) -> Self {
        Self { opcode, imm_u32: 0, imm_f32, _pad: 0 }
    }
}

/// Pre-fused RGB LUT + optional CIE LCH (D65) saturation for GPU `color_formula` execution.
#[derive(Debug, Clone)]
pub struct GpuColorFormula {
    pub rgb_lut: Option<[u32; 256]>,
    pub saturation: Option<f32>,
}

impl GpuColorFormula {
    /// Pack separate `[u8; 256]` R/G/B LUTs (e.g. from Gamma + Sigmoidal) into 256 `u32` words.
    pub fn pack_rgb_luts(r: &[u8; 256], g: &[u8; 256], b: &[u8; 256]) -> [u32; 256] {
        let mut out = [0u32; 256];
        for i in 0..256 {
            out[i] = (r[i] as u32) | ((g[i] as u32) << 8) | ((b[i] as u32) << 16);
        }
        out
    }

    /// Build Gamma + Sigmoidal LUT + optional LCH Saturation directly.
    #[cfg(test)]
    pub fn from_gamma_sigmoidal_sat(
        gamma: Option<f32>,
        sigmoidal: Option<(f32, f32)>,
        saturation: Option<f32>,
    ) -> Self {
        let rgb_lut = if gamma.is_some() || sigmoidal.is_some() {
            let mut lut = [0u8; 256];
            for (i, slot) in lut.iter_mut().enumerate() {
                let mut v = (i as f32) / 255.0;
                if let Some(g) = gamma {
                    v = v.clamp(0.0, 1.0).powf(1.0 / g);
                }
                if let Some((contrast, bias)) = sigmoidal {
                    let s0 = 1.0 / (1.0 + (contrast * bias).exp());
                    let s1 = 1.0 / (1.0 + (contrast * (bias - 1.0)).exp());
                    let sv = 1.0 / (1.0 + (contrast * (bias - v)).exp());
                    v = ((sv - s0) / (s1 - s0)).clamp(0.0, 1.0);
                }
                *slot = (v * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            Some(Self::pack_rgb_luts(&lut, &lut, &lut))
        } else {
            None
        };
        Self {
            rgb_lut,
            saturation,
        }
    }
}

#[cfg(test)]
mod tests {
    use bytemuck::Zeroable;
    use cogzilla_kernel::expr_vm::{
        DIV_EPSILON, ExprArithmetic, ExprCapabilities, GPU_MAX_BANDS as KERNEL_GPU_MAX_BANDS,
        GPU_MAX_OPS as KERNEL_GPU_MAX_OPS, MAX_VM_STACK, Op, OpBudget,
    };

    use super::{GPU_MAX_BANDS, GPU_MAX_OPS, GpuColorFormula, GpuInstr};

    /// Pin that every `case <N>u:` in `common_expr_vm.wgsl` is in exact 1-to-1 bijection
    /// with `Op::GPU_WIRE_OPCODES` and that WGSL VM constants match `ExprCapabilities::GPU_WGSL`.
    #[test]
    fn wgsl_switch_matches_kernel_wire_opcodes() {
        assert_eq!(GpuInstr::push_const(0.0).opcode, Op::PushConst(0.0).wire_opcode().unwrap());
        assert_eq!(GpuInstr::load_band(0).opcode, Op::LoadBand(0).wire_opcode().unwrap());

        let wgsl = crate::shaders::COMMON_EXPR_VM_WGSL.as_str();

        // Verify WGSL VM constants match `ExprCapabilities::GPU_WGSL` and kernel limits.
        let parse_wgsl_const = |name: &str| -> String {
            wgsl.lines()
                .find_map(|line| {
                    let rest = line.trim().strip_prefix(&format!("const {name}:"))?;
                    let (_, val) = rest.split_once('=')?;
                    Some(val.trim().trim_end_matches(';').to_string())
                })
                .unwrap_or_else(|| panic!("missing WGSL constant `const {name}:`"))
        };
        let wgsl_max_bands: usize = parse_wgsl_const("EXPR_VM_MAX_BANDS")
            .trim_end_matches('u')
            .parse()
            .unwrap();
        let wgsl_stack_depth: usize = parse_wgsl_const("EXPR_VM_STACK_DEPTH")
            .trim_end_matches('u')
            .parse()
            .unwrap();
        let wgsl_div_eps: f32 = parse_wgsl_const("EXPR_VM_DIV_EPSILON").parse().unwrap();
        assert_eq!(GPU_MAX_BANDS, KERNEL_GPU_MAX_BANDS);
        assert_eq!(GPU_MAX_OPS, KERNEL_GPU_MAX_OPS);
        assert_eq!(wgsl_max_bands, GPU_MAX_BANDS);
        assert_eq!(ExprCapabilities::GPU_WGSL.max_bands, Some(wgsl_max_bands));
        assert_eq!(ExprCapabilities::GPU_WGSL.max_ops, OpBudget::Hard(GPU_MAX_OPS));
        assert_eq!(wgsl_stack_depth, MAX_VM_STACK);
        assert_eq!(
            ExprCapabilities::GPU_WGSL.arithmetic,
            ExprArithmetic::Tile { div_epsilon: wgsl_div_eps }
        );
        assert_eq!(wgsl_div_eps, DIV_EPSILON);
        let mut wgsl_cases: Vec<(String, u32)> = Vec::new();
        for line in wgsl.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("case ")
                && let Some((num_str, after)) = rest.split_once("u:")
                && let Ok(n) = num_str.parse::<u32>()
            {
                let comment = after
                    .split_once("//")
                    .map(|(_, c)| c.split_whitespace().next().unwrap_or(""))
                    .unwrap_or("")
                    .to_string();
                wgsl_cases.push((comment, n));
            }
        }
        wgsl_cases.sort_by_key(|(_, id)| *id);
        for pair in wgsl_cases.windows(2) {
            assert_ne!(
                pair[0].1, pair[1].1,
                "duplicate WGSL switch case ID {}u in assembled common_expr_vm.wgsl",
                pair[0].1
            );
        }
        let expected: Vec<(String, u32)> = Op::GPU_WIRE_OPCODES
            .iter()
            .map(|&(name, id)| (name.to_string(), id))
            .collect();
        assert_eq!(
            wgsl_cases.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
            expected.iter().map(|(_, id)| *id).collect::<Vec<_>>(),
            "common_expr_vm.wgsl switch case IDs drifted from Op::GPU_WIRE_OPCODES"
        );
        // Verify each case's ID and that its comment names the matching opcode (for ops >= 28
        // where comments match Op variant names verbatim, plus all pilot ops).
        for ((wname, wid), (ename, eid)) in wgsl_cases.iter().zip(expected.iter()) {
            assert_eq!(wid, eid);
            if *wid >= 28 || matches!(*wid, 13 | 33 | 42) {
                assert_eq!(wname, ename, "WGSL case {wid}u comment '{wname}' != expected '{ename}'");
            }
        }
    }

    #[test]
    fn gpu_instr_push_const_preserves_f32_bit_patterns() {
        for v in [0.0f32, -0.0, 1.5, -42.25, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let ins = GpuInstr::push_const(v);
            assert_eq!(ins.opcode, Op::PushConst(v).wire_opcode().unwrap());
            assert_eq!(ins.imm_u32, 0);
            assert_eq!(ins.imm_f32.to_bits(), v.to_bits());
            assert_eq!(ins._pad, 0);
        }
    }

    #[test]
    fn gpu_instr_load_band_encodes_slot_in_imm_u32() {
        for slot in 0u32..8 {
            let ins = GpuInstr::load_band(slot);
            assert_eq!(ins.opcode, Op::LoadBand(slot as u8).wire_opcode().unwrap());
            assert_eq!(ins.imm_u32, slot);
            assert_eq!(ins.imm_f32.to_bits(), 0.0f32.to_bits());
            assert_eq!(ins._pad, 0);
        }
    }

    #[test]
    fn gpu_instr_op_encodes_arithmetic_math_comparison_bitwise_and_ternary() {
        let cases = [
            (Op::Add, 2u32),
            (Op::Sub, 3),
            (Op::Mul, 4),
            (Op::Div, 5),
            (Op::Pow, 6),
            (Op::Neg, 7),
            (Op::Log10, 8),
            (Op::Exp, 12),
            (Op::Sqrt, 13),
            (Op::Sin, 15),
            (Op::Clip, 20),
            (Op::Lt, 21),
            (Op::Eq, 25),
            (Op::Where, 27),
            (Op::BitAnd, 33),
            (Op::BitOr, 34),
            (Op::BitNot, 35),
            (Op::Arctan2, 42),
            (Op::BitXor, 47),
            (Op::Shl, 49),
            (Op::Shr, 50),
            (Op::Bit, 51),
        ];
        for (op, expected_id) in cases {
            let wire = op.wire_opcode().expect("expected GPU wire opcode");
            assert_eq!(wire, expected_id);
            let ins = GpuInstr::op(wire);
            assert_eq!(ins.opcode, expected_id);
            assert_eq!(ins.imm_u32, 0);
            assert_eq!(ins.imm_f32.to_bits(), 0.0f32.to_bits());
            assert_eq!(ins._pad, 0);
        }
    }

    #[test]
    fn gpu_instr_op_u32_encodes_in_arity() {
        let wire = Op::In(5).wire_opcode().unwrap();
        let ins = GpuInstr::op_u32(wire, 5);
        assert_eq!(ins.opcode, 52);
        assert_eq!(ins.imm_u32, 5);
        assert_eq!(ins.imm_f32.to_bits(), 0.0f32.to_bits());
        assert_eq!(ins._pad, 0);
    }

    #[test]
    fn gpu_instr_op_f32_encodes_mod_pow2_divisor() {
        let wire = Op::ModPow2(16.0).wire_opcode().unwrap();
        let ins = GpuInstr::op_f32(wire, 16.0);
        assert_eq!(ins.opcode, 32);
        assert_eq!(ins.imm_u32, 0);
        assert_eq!(ins.imm_f32.to_bits(), 16.0f32.to_bits());
        assert_eq!(ins._pad, 0);
    }

    #[test]
    fn cpu_only_opcodes_have_no_gpu_wire_opcode() {
        let cpu_only = [
            Op::IsFinite,
            Op::IsNan,
            Op::IsInf,
            Op::Median(3),
            Op::Std(3),
            Op::Var(3),
            Op::LoadStage(0),
        ];
        for op in cpu_only {
            assert_eq!(op.wire_opcode(), None, "{op:?} should not have a GPU wire opcode");
            assert!(!op.gpu_supported(), "{op:?} should report gpu_supported() == false");
        }
    }

    #[test]
    fn gpu_instr_pod_layout_matches_16_byte_wire_format() {
        assert_eq!(std::mem::size_of::<GpuInstr>(), 16);
        assert_eq!(std::mem::align_of::<GpuInstr>(), 4);

        let zero = GpuInstr::zeroed();
        assert_eq!(bytemuck::bytes_of(&zero), &[0u8; 16]);

        let ins = GpuInstr {
            opcode: 0x0102_0304,
            imm_u32: 0x0506_0708,
            imm_f32: -3.25,
            _pad: 0,
        };
        let bytes = bytemuck::bytes_of(&ins);
        assert_eq!(&bytes[0..4], &0x0102_0304u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &0x0506_0708u32.to_le_bytes());
        assert_eq!(&bytes[8..12], &(-3.25f32).to_bits().to_le_bytes());
        assert_eq!(&bytes[12..16], &0u32.to_le_bytes());
    }

    #[test]
    fn color_formula_pack_rgb_luts_packs_channels_in_low_24_bits() {
        let mut r = [0u8; 256];
        let mut g = [0u8; 256];
        let mut b = [0u8; 256];
        for i in 0..256 {
            r[i] = i as u8;
            g[i] = (255 - i) as u8;
            b[i] = (i as u8) ^ 0x5a;
        }
        let packed = GpuColorFormula::pack_rgb_luts(&r, &g, &b);
        for i in 0..256 {
            let word = packed[i];
            assert_eq!((word & 0xff) as u8, r[i]);
            assert_eq!(((word >> 8) & 0xff) as u8, g[i]);
            assert_eq!(((word >> 16) & 0xff) as u8, b[i]);
            assert_eq!(word >> 24, 0, "top byte must remain zero");
        }
    }

    #[test]
    fn color_formula_without_gamma_or_sigmoidal_omits_rgb_lut() {
        let formula = GpuColorFormula::from_gamma_sigmoidal_sat(None, None, Some(1.35));
        assert!(formula.rgb_lut.is_none());
        assert_eq!(formula.saturation, Some(1.35));
    }

    #[test]
    fn color_formula_unit_gamma_produces_identity_lut() {
        let formula = GpuColorFormula::from_gamma_sigmoidal_sat(Some(1.0), None, None);
        let lut = formula.rgb_lut.expect("gamma=1.0 should build LUT");
        assert!(formula.saturation.is_none());
        for (i, &word) in lut.iter().enumerate() {
            let v = i as u32;
            assert_eq!(word, v | (v << 8) | (v << 16));
        }
    }

    #[test]
    fn color_formula_gamma_2_lifts_midtones_monotonically() {
        let formula = GpuColorFormula::from_gamma_sigmoidal_sat(Some(2.0), None, None);
        let lut = formula.rgb_lut.expect("gamma=2.0 should build LUT");
        let r: Vec<u8> = lut.iter().map(|&w| (w & 0xff) as u8).collect();
        assert_eq!(r[0], 0);
        assert_eq!(r[255], 255);
        let expected_mid = ((128.0f32 / 255.0).sqrt() * 255.0).round() as u8;
        assert_eq!(r[128], expected_mid);
        assert!(r.windows(2).all(|w| w[0] <= w[1]), "gamma LUT must be monotonic");
    }

    #[test]
    fn color_formula_sigmoidal_pins_endpoints_and_matches_normalized_logistic() {
        let contrast = 8.0f32;
        let bias = 0.5f32;
        let formula = GpuColorFormula::from_gamma_sigmoidal_sat(None, Some((contrast, bias)), None);
        let lut = formula.rgb_lut.expect("sigmoidal should build LUT");
        let r: Vec<u8> = lut.iter().map(|&w| (w & 0xff) as u8).collect();
        assert_eq!(r[0], 0);
        assert_eq!(r[255], 255);
        assert!(r.windows(2).all(|w| w[0] <= w[1]), "sigmoidal LUT must be monotonic");

        let s0 = 1.0 / (1.0 + (contrast * bias).exp());
        let s1 = 1.0 / (1.0 + (contrast * (bias - 1.0)).exp());
        for idx in [32usize, 64, 128, 192, 224] {
            let v = idx as f32 / 255.0;
            let sv = 1.0 / (1.0 + (contrast * (bias - v)).exp());
            let expected = (((sv - s0) / (s1 - s0)).clamp(0.0, 1.0) * 255.0).round() as u8;
            assert_eq!(r[idx], expected, "mismatch at LUT index {idx}");
        }
    }

    #[test]
    fn color_formula_applies_gamma_before_sigmoidal() {
        let gamma = 2.0f32;
        let contrast = 6.0f32;
        let bias = 0.5f32;
        let formula =
            GpuColorFormula::from_gamma_sigmoidal_sat(Some(gamma), Some((contrast, bias)), Some(1.2));
        let lut = formula.rgb_lut.expect("combined formula should build LUT");
        assert_eq!(formula.saturation, Some(1.2));

        let v = (64.0f32 / 255.0).powf(1.0 / gamma);
        let s0 = 1.0 / (1.0 + (contrast * bias).exp());
        let s1 = 1.0 / (1.0 + (contrast * (bias - 1.0)).exp());
        let sv = 1.0 / (1.0 + (contrast * (bias - v)).exp());
        let expected = (((sv - s0) / (s1 - s0)).clamp(0.0, 1.0) * 255.0).round() as u8;
        assert_eq!((lut[64] & 0xff) as u8, expected);
    }
}
