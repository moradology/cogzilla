use super::*;

#[test]
fn roundtrip_u64() {
    for &v in &[0u64, 1, 127, 128, 300, u32::MAX as u64, u64::MAX] {
        let mut buf = Vec::new();
        encode_varint_u64(v, &mut buf);
        let mut pos = 0;
        assert_eq!(decode_varint_u64(&buf, &mut pos), Ok(v));
        assert_eq!(pos, buf.len());
    }
}

#[test]
fn rejects_eof_and_overflow() {
    let mut pos = 0;
    assert_eq!(
        decode_varint_u64(&[0x80], &mut pos),
        Err(VarintError::UnexpectedEof)
    );
    let mut pos = 0;
    assert_eq!(
        decode_varint_u64(
            &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02],
            &mut pos
        ),
        Err(VarintError::Overflow)
    );
}
