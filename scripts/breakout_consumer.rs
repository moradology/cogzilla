//! Compile as an independent application. Use only Cogzilla's public imports.
use cogzilla_kernel::{ColormapName, expr_vm::Op, vector::shoelace_2x_f64};
use cogzilla_raster::Affine2D;
use cogzilla_zonal::{StatScalar, StatsOptions, compute_weighted_step_band_stats};

fn main() {
    let affine: cogzilla_kernel::Affine2D = Affine2D::from_gdal([0., 1., 0., 2., 0., -1.]);
    assert_eq!(affine.forward(0.5, 0.5), (0.5, 1.5));
    let _: &cogzilla_kernel::ColormapLut = ColormapName::Viridis.lut();
    assert_eq!(Op::LoadBand(0).wire_opcode(), Some(1));
    let ring = [[0., 0.], [2., 0.], [0., 2.], [0., 0.]];
    assert_eq!(shoelace_2x_f64(&ring).abs(), 4.);
    let stats = compute_weighted_step_band_stats(
        &[10., 20., f64::NAN, 30.],
        &[1., 0.5, 1., 0.5],
        "b1",
        &StatsOptions::default(),
    );
    assert_eq!(stats.mean, Some(17.5));
    assert!(matches!(stats.max, Some(StatScalar::F64(30.))));
}
