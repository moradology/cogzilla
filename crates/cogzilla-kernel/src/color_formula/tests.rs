use super::*;

#[test]
fn space_separated_and_ordered_saturation_and_channel_validation() {
    // Space-separated rio-color formula must match comma-separated
    let f_space = ColorFormula::parse("Gamma RGB 2.0 Saturation 0.0 Sigmoidal RGB 5 0.5").unwrap();
    let f_comma = ColorFormula::parse("Gamma RGB 2.0, Saturation 0.0, Sigmoidal RGB 5 0.5").unwrap();
    assert_eq!(f_space.apply_rgb(200, 100, 50), f_comma.apply_rgb(200, 100, 50));

    // Ordering: Saturation 0.0 -> Gamma R 2.0 must produce R != G (unlike Gamma first then Saturation 0.0)
    let sat_then_gamma = ColorFormula::parse("Saturation 0.0 Gamma R 2.0").unwrap();
    let (r1, g1, b1) = sat_then_gamma.apply_rgb(200, 100, 50);
    assert!(r1 > g1 && g1 == b1, "expected red boosted after desaturate, got ({r1},{g1},{b1})");

    // Negative sigmoidal contrast is valid (reduces contrast)
    assert!(ColorFormula::parse("Sigmoidal RGB -5 0.5").is_ok());

    // Unknown channel letters must be rejected
    assert!(ColorFormula::parse("Gamma XYZ 1.5").is_err());
}
