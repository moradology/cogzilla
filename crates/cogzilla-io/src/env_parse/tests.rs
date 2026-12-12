use super::*;

#[test]
fn parse_bool_str_accepts_canonical_truthy_and_falsy_values() {
    for truthy in [
        "1", "true", "TRUE", "True", "yes", "YES", "on", "ON", "  true  ", "\tyes\n",
    ] {
        assert_eq!(parse_bool_str(truthy), Some(true), "truthy: {truthy:?}");
    }
    for falsy in [
        "0",
        "false",
        "FALSE",
        "False",
        "no",
        "NO",
        "off",
        "OFF",
        "  false  ",
        "\t0\n",
    ] {
        assert_eq!(parse_bool_str(falsy), Some(false), "falsy: {falsy:?}");
    }
    for invalid in [
        "", "   ", "maybe", "2", "t", "f", "y", "n", "enabled", "disabled",
    ] {
        assert_eq!(parse_bool_str(invalid), None, "invalid: {invalid:?}");
    }
}
