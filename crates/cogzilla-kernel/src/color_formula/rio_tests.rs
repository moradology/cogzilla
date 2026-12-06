use super::*;

/// What color-operations makes of each formula, recorded with rio-tiler's own steps.
const RIO: &str = include_str!("../../tests/data/color_formula_rio.txt");

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// The formulas of one section of the recording, with their R, G and B bytes.
fn section(name: &str) -> Vec<(String, [Vec<u8>; 3])> {
    let mut lines = RIO.lines().skip_while(|l| !l.starts_with(name)).skip(1);
    let mut out = Vec::new();
    for line in lines.by_ref() {
        let Some((formula, rest)) = line.split_once('|') else { break };
        let mut channels = rest.split('|').map(hex);
        out.push((formula.to_string(), [channels.next().unwrap(), channels.next().unwrap(), channels.next().unwrap()]));
    }
    out
}

#[test]
fn every_byte_goes_where_rio_tiler_puts_it() {
    let cases = section("lut:");
    assert_eq!(cases.len(), 9);
    for (formula, [r, g, b]) in cases {
        let f = ColorFormula::parse(&formula).unwrap();
        for i in 0..=255u8 {
            let got = f.apply_rgb(i, i, i);
            assert_eq!(got, (r[usize::from(i)], g[usize::from(i)], b[usize::from(i)]), "{formula}: byte {i}");
        }
    }
}

#[test]
fn saturation_lands_where_rio_tiler_puts_it() {
    let cases = section("grid:");
    assert_eq!(cases.len(), 4);
    let levels: Vec<u8> = (0..16).map(|i| (i * 17) as u8).collect();
    for (formula, [r, g, b]) in cases {
        let f = ColorFormula::parse(&formula).unwrap();
        let mut i = 0;
        for &red in &levels {
            for &green in &levels {
                for &blue in &levels {
                    assert_eq!(f.apply_rgb(red, green, blue), (r[i], g[i], b[i]), "{formula}: ({red}, {green}, {blue})");
                    i += 1;
                }
            }
        }
    }
}

#[test]
fn the_threshold_search_gives_the_exact_byte() {
    let mut c = -0.01f64;
    while c < 1.02 {
        assert_eq!(lin_to_byte(c), lin_to_byte_exact(c), "{c}");
        c += 1.0 / 99_991.0;
    }
    for k in 0..256 {
        let edge = byte_thresholds()[k];
        for c in [edge, f64::from_bits(edge.to_bits().saturating_sub(1)), f64::from_bits(edge.to_bits() + 1)] {
            assert_eq!(lin_to_byte(c), lin_to_byte_exact(c), "byte {k} at {c}");
        }
    }
}

#[test]
fn sigmoidal_rejects_out_of_range_bias_and_keeps_sub_epsilon_contrast_identity() {
    assert!(ColorFormula::parse("Sigmoidal RGB 10 1.5").is_err());
    assert!(ColorFormula::parse("Sigmoidal RGB 10 -0.1").is_err());
    assert!(ColorFormula::parse("Sigmoidal RGB 1000 5").is_err());
    for expr in ["Sigmoidal RGB 1e-20 0.5", "Sigmoidal RGB -1e-20 0.5"] {
        let f = ColorFormula::parse(expr).unwrap();
        assert_eq!(f.apply_rgb(10, 128, 250), (10, 128, 250), "{expr} must be identity");
    }
}
