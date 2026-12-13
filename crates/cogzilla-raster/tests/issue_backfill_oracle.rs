//! Ignored differential oracle cases surfacing #2844 (`cogzilla-raster`).

use cogzilla_raster::slab::{AlignedF32Slab, BandData};

fn slab_from(vals: &[f32]) -> AlignedF32Slab {
    let mut s = AlignedF32Slab::filled(vals.len(), 0.0);
    s.as_mut_slice().copy_from_slice(vals);
    s
}

#[test]
#[ignore = "tracks #2844: get_complex_f32 returns raw (NaN, 5.0)/(Inf, 5.0) instead of (NaN, NaN)"]
fn get_complex_f32_normalizes_non_finite_pairs_to_nan_nan_2844() {
    let band = BandData::ComplexF32 {
        re: slab_from(&[f32::NAN, f32::INFINITY]),
        im: slab_from(&[5.0, 5.0]),
    };
    let (r0, i0) = band.get_complex_f32(0);
    assert!(
        r0.is_nan() && i0.is_nan(),
        "expected (NaN, NaN) for (NaN, 5.0), got ({r0}, {i0})"
    );
    let (r1, i1) = band.get_complex_f32(1);
    assert!(
        r1.is_nan() && i1.is_nan(),
        "expected (NaN, NaN) for (Inf, 5.0), got ({r1}, {i1})"
    );
}

#[test]
#[ignore = "tracks #2844: get_complex_f64 returns raw (NaN, 5.0)/(Inf, 5.0) instead of (NaN, NaN)"]
fn get_complex_f64_normalizes_non_finite_pairs_to_nan_nan_2844() {
    let band = BandData::ComplexF64 {
        re: vec![f64::NAN, f64::INFINITY].into_boxed_slice(),
        im: vec![5.0, 5.0].into_boxed_slice(),
    };
    let (r0, i0) = band.get_complex_f64(0);
    assert!(
        r0.is_nan() && i0.is_nan(),
        "expected (NaN, NaN) for (NaN, 5.0), got ({r0}, {i0})"
    );
    let (r1, i1) = band.get_complex_f64(1);
    assert!(
        r1.is_nan() && i1.is_nan(),
        "expected (NaN, NaN) for (Inf, 5.0), got ({r1}, {i1})"
    );
}
