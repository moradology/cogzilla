use super::Band0;

#[test]
fn band0_rejects_zero_and_oob() {
    assert!(Band0::from_1based(0, 4).is_err());
    assert!(Band0::from_1based(5, 4).is_err());
    let b1 = Band0::from_1based(1, 4).unwrap();
    assert_eq!(b1.as_u16(), 0);
    assert_eq!(b1.to_1based(), 1);
    let b4 = Band0::from_1based(4, 4).unwrap();
    assert_eq!(b4.as_usize(), 3);
    assert_eq!(b4.to_1based(), 4);
}
