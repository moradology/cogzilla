use super::*;
use crate::algorithms::{DEFAULT_LUPTON_Q, DEFAULT_LUPTON_STRETCH};
use serde_json::json;

fn parse(name: &str, v: Value) -> BandAlgorithm {
    let def = lookup_algorithm(name).unwrap();
    BandAlgorithm::from_checked_params(def, v.as_object().unwrap())
        .unwrap()
        .unwrap()
}

#[test]
fn from_checked_params_matches_canonical_params_and_pansharpen_sigma() {
    // LuptonRgb defaults and aliases (Q / min scalar / minimum array / lax string numbers)
    assert_eq!(
        parse("lupton_rgb", json!({})),
        BandAlgorithm::LuptonRgb {
            q: DEFAULT_LUPTON_Q as f32,
            stretch: DEFAULT_LUPTON_STRETCH as f32,
            minimum: [0.0; 3],
        }
    );
    assert_eq!(
        parse(
            "lupton_rgb",
            json!({"Q": "12.5", "stretch": 0.25, "min": 2.0})
        ),
        BandAlgorithm::LuptonRgb {
            q: 12.5,
            stretch: 0.25,
            minimum: [2.0; 3]
        }
    );
    assert_eq!(
        parse("lupton_rgb", json!({"q": 4.0, "minimum": ["1", 2.5, 3]})),
        BandAlgorithm::LuptonRgb {
            q: 4.0,
            stretch: 0.5,
            minimum: [1.0, 2.5, 3.0]
        }
    );
    // Canonical keys win over aliases when both are present (`q` > `Q`, `minimum` > `min`)
    assert_eq!(
        parse(
            "lupton_rgb",
            json!({"q": 3.0, "Q": 9.0, "minimum": [1.0, 2.0, 3.0], "min": 5.0})
        ),
        BandAlgorithm::LuptonRgb {
            q: 3.0,
            stretch: 0.5,
            minimum: [1.0, 2.0, 3.0]
        }
    );

    // Pansharpen: method trimming, float_list weights, and sigma delegated to PansharpenParams::with_hpm_sigma
    let expected_ratio = PansharpenParams::default().with_hpm_sigma(1.5).hpm_ratio;
    assert_eq!(
        parse(
            "pansharpen",
            json!({"method": " hpm ", "weights": [0.3, "0.4", 0.3], "sigma": 1.5})
        ),
        BandAlgorithm::Pansharpen {
            method: PansharpenMethod::Hpm,
            weights: Some(vec![0.3, 0.4, 0.3]),
            hpm_ratio: Some(expected_ratio),
        }
    );
    assert_eq!(
        parse(
            "pansharpen",
            json!({"method": "brovey", "ratio": "4.0", "sigma": 1.5})
        ),
        BandAlgorithm::Pansharpen {
            method: PansharpenMethod::Brovey,
            weights: None,
            hpm_ratio: Some(4.0),
        }
    );

    // Lax booleans and trimmed string enums
    assert_eq!(
        parse(
            "lee",
            json!({"window": "9", "looks": "4.5", "to_db": "yes"})
        ),
        BandAlgorithm::Speckle(SpeckleAlgorithm::Lee {
            window: 9,
            looks: 4.5,
            to_db: true
        })
    );
    assert_eq!(
        parse("curvature", json!({"kind": " profile ", "buffer": true})),
        BandAlgorithm::Curvature {
            kind: CurvatureKind::Profile,
            buffer: 1,
            z: 1.0
        }
    );
    assert_eq!(
        parse(
            "openness",
            json!({"kind": " negative ", "radius": 16, "directions": 12})
        ),
        BandAlgorithm::Openness {
            kind: OpennessKind::Negative,
            radius: 16,
            directions: 12,
            z: 1.0
        }
    );
    assert_eq!(
        parse("shadows", json!({"angle_altitude": "35.5"})),
        BandAlgorithm::Shadows {
            azimuth: 315.0,
            altitude: 35.5,
            radius: 32,
            z: 1.0,
            penumbra_deg: 0.53
        }
    );
    assert_eq!(
        parse("lee", json!({"enl": "6"})),
        parse("lee", json!({"looks": 6}))
    );
    for increment in [0, -1] {
        let params = json!({"increment": increment});
        let obj = params.as_object().unwrap();
        assert!(alg_params::check("contours", obj).is_err());
        assert!(
            BandAlgorithm::from_checked_params(lookup_algorithm("contours").unwrap(), obj).is_err()
        );
    }
}
