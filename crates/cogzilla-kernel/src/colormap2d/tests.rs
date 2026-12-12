use super::*;
use crate::colormap::{ColormapKeys, ColormapSpace, CustomColormapLookup, JsonKind};
use crate::oklab::lerp_oklab_rgba;
use crate::oklab::{oklab_to_srgb, srgb_to_oklab};

#[test]
fn oklab_matches_ottosson_reference_triples() {
    // https://bottosson.github.io/posts/oklab/ (sRGB primaries and white).
    let cases: [([u8; 3], [f32; 3]); 4] = [
        ([255, 255, 255], [1.0, 0.0, 0.0]),
        ([255, 0, 0], [0.627_955, 0.224_863, 0.125_846]),
        ([0, 255, 0], [0.866_440, -0.233_888, 0.179_498]),
        ([0, 0, 255], [0.452_014, -0.032_457, -0.311_528]),
    ];
    for (rgb, want) in cases {
        let got = srgb_to_oklab(rgb);
        for k in 0..3 {
            assert!(
                (got[k] - want[k]).abs() < 1e-3,
                "{rgb:?}: {got:?} vs {want:?}"
            );
        }
        assert_eq!(oklab_to_srgb(got), rgb);
    }
}

#[test]
fn lut_corners_are_the_stops_and_names_round_trip() {
    for name in Colormap2dName::ALL {
        let lut = name.lut();
        let [c00, c10, c01, c11] = name.corners().map(|[r, g, b]| [r, g, b, 255]);
        assert_eq!(
            [
                lut.at(0, 0),
                lut.at(255, 0),
                lut.at(0, 255),
                lut.at(255, 255)
            ],
            [c00, c10, c01, c11]
        );
        assert_eq!(lut.lookup(1.0, 0.0), c10);
        assert_eq!(name.as_str().parse::<Colormap2dName>().unwrap(), name);
    }
    assert_eq!(
        "Stevens-BlueGold".parse::<Colormap2dName>().unwrap(),
        Colormap2dName::BlueOrange
    );
    assert!("viridis".parse::<Colormap2dName>().is_err());
}

#[test]
fn non_finite_in_either_channel_is_transparent() {
    let lut = Colormap2dName::JoshuaStevens.lut();
    let x = [0.0, f32::NAN, 5.0, f32::INFINITY, 10.0];
    let y = [0.0, 5.0, f32::NAN, 5.0, 10.0];
    let mut out = [1u8; 20];
    colorize_bivariate_rgba(&x, &y, (0.0, 10.0), (0.0, 10.0), lut, &mut out);
    assert_eq!(&out[0..4], &lut.at(0, 0));
    for px in [1, 2, 3] {
        assert_eq!(&out[px * 4..px * 4 + 4], &[0, 0, 0, 0]);
    }
    assert_eq!(&out[16..20], &lut.at(255, 255));
    assert_eq!(lut.lookup(f32::NAN, 0.5), [0; 4]);
}

#[test]
fn legend_png_has_requested_size() {
    let png = render_legend_png(Colormap2dName::TealMagenta.lut(), 64).unwrap();
    assert_eq!(&png[1..4], b"PNG");
    assert_eq!(u32::from_be_bytes(png[16..20].try_into().unwrap()), 64);
    assert_eq!(png[25], 6, "RGBA8 colour type");
    assert!(render_legend_png(Colormap2dName::TealMagenta.lut(), 0).is_err());
}

#[test]
fn oklab_baked_linear_colormap_matches_direct_interpolation() {
    let (c0, c1) = ([0, 0, 255, 255], [255, 0, 0, 128]);
    let linear = JsonKind::Linear(ColormapSpace::Oklab);
    let cm = CustomColormapLookup::from_json(
        r##"{"0":"#0000ff","255":"#ff000080"}"##,
        linear,
        ColormapKeys::Rescaled,
    )
    .unwrap()
    .unwrap();
    for v in 0..=255u8 {
        let got = cm.color(f32::from(v), 0.0, 255.0);
        let want = lerp_oklab_rgba(c0, c1, f32::from(v) / 255.0);
        for k in 0..4 {
            assert!(got[k].abs_diff(want[k]) <= 1, "v={v}: {got:?} vs {want:?}");
        }
    }
    // Perceptual midpoint is brighter than the muddy sRGB `#800080`.
    let mid = cm.color(127.5, 0.0, 255.0);
    assert!(srgb_to_oklab([mid[0], mid[1], mid[2]])[0] > srgb_to_oklab([128, 0, 128])[0]);
}

#[test]
fn oklab_linear_colormap_keeps_closely_spaced_stops() {
    let linear = JsonKind::Linear(ColormapSpace::Oklab);
    let cm = CustomColormapLookup::from_json(
        r##"{"0":"#000000","1":"#ffffff","1000":"#000000"}"##,
        linear,
        ColormapKeys::Raw,
    )
    .unwrap()
    .unwrap();
    assert_eq!(cm.color(1.0, 0.0, 1000.0), [255, 255, 255, 255]);
    assert_eq!(cm.color(0.0, 0.0, 1000.0), [0, 0, 0, 255]);
    assert_eq!(cm.color(1000.0, 0.0, 1000.0), [0, 0, 0, 255]);
}
