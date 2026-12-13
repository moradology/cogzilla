//! Ignored differential oracle cases surfacing #2844 (`cogzilla-kernel`).

use cogzilla_kernel::eval_coherence_plane;

#[test]
#[ignore = "tracks #2844: sliding-window complex coherence loses signal to catastrophic cancellation"]
fn eval_coherence_plane_resists_sliding_window_cancellation_2844() {
    // out_w=2, out_h=1, halo=1 -> padded 4x3.
    // Identical bands with [2^30, 1, 1, 1] on every row:
    // second output pixel (x=1) covers 3x3 of all 1.0s, so true coherence is 1.0.
    let big = (1u64 << 30) as f32;
    let re = vec![
        big, 1.0, 1.0, 1.0, //
        big, 1.0, 1.0, 1.0, //
        big, 1.0, 1.0, 1.0,
    ];
    let im = vec![0.0f32; 12];
    let out = eval_coherence_plane(&re, &im, &re, &im, 2, 1, 1);
    assert!(
        (out[1] - 1.0).abs() < 1e-4,
        "expected coherence ~1.0 for identical 3x3 unit window, got {}",
        out[1]
    );
}
