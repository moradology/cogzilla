//! Ignored differential oracle cases surfacing #2845 (`cogzilla-zonal`).

use cogzilla_zonal::{BandStatsAcc, BandStatsFinalize, StatCount, StatsOptions};

#[test]
#[ignore = "tracks #2845: from_u8_slice ignores unscale/scale/offset and nodata_override supplied at finalize_typed"]
fn from_u8_slice_applies_finalize_scale_offset_and_nodata_2845() {
    let opts = StatsOptions::default();
    let stats = BandStatsAcc::from_u8_slice(&[1, 2, 255], None).finalize_typed(&BandStatsFinalize {
        denom_pixels: 3,
        unscale: true,
        scale: 2.0,
        offset: 1.0,
        nodata_override: Some(255.0),
        description: "b1",
        opts: &opts,
        dtype: None,
    });
    assert_eq!(
        stats.count,
        StatCount::Int(2),
        "nodata_override=255 must exclude 255"
    );
    let mean = stats.mean.expect("mean must be present");
    assert!(
        (mean - 4.0).abs() < 1e-6,
        "expected unscaled mean 4.0 for [1,2]*2+1, got {mean}"
    );
}

#[test]
#[ignore = "tracks #2845: from_bool_slice ignores unscale/scale/offset supplied at finalize_typed"]
fn from_bool_slice_applies_finalize_scale_offset_2845() {
    let opts = StatsOptions::default();
    let stats =
        BandStatsAcc::from_bool_slice(&[0, 5], None).finalize_typed(&BandStatsFinalize {
            denom_pixels: 2,
            unscale: true,
            scale: 10.0,
            offset: 2.0,
            nodata_override: None,
            description: "b1",
            opts: &opts,
            dtype: None,
        });
    let mean = stats.mean.expect("mean must be present");
    assert!(
        (mean - 7.0).abs() < 1e-6,
        "expected unscaled mean 7.0 for [0,1]*10+2, got {mean}"
    );
}

#[test]
#[ignore = "tracks #2845: from_u16_slice ignores unscale/scale/offset and nodata_override supplied at finalize_typed"]
fn from_u16_slice_applies_finalize_scale_offset_and_nodata_2845() {
    let opts = StatsOptions::default();
    let stats =
        BandStatsAcc::from_u16_slice(&[10, 20, 65535], None).finalize_typed(&BandStatsFinalize {
            denom_pixels: 3,
            unscale: true,
            scale: 0.1,
            offset: 5.0,
            nodata_override: Some(65535.0),
            description: "b1",
            opts: &opts,
            dtype: None,
        });
    assert_eq!(
        stats.count,
        StatCount::Int(2),
        "nodata_override=65535 must exclude 65535"
    );
    let mean = stats.mean.expect("mean must be present");
    assert!(
        (mean - 6.5).abs() < 1e-6,
        "expected unscaled mean 6.5 for [10,20]*0.1+5, got {mean}"
    );
}
