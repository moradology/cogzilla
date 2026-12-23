use std::collections::HashMap;

/// Minimal TIFF MSB-first early-change LZW encoder for test fixtures.
pub(crate) fn encode_tiff_lzw(data: &[u8]) -> Vec<u8> {
    const CLEAR: u16 = 256;
    const EOI: u16 = 257;
    let mut out = Vec::new();
    let mut bit_buf: u64 = 0;
    let mut bit_count: u32 = 0;
    let push_code = |code: u16, bits: u32, buf: &mut u64, cnt: &mut u32, dst: &mut Vec<u8>| {
        *buf = (*buf << bits) | u64::from(code);
        *cnt += bits;
        while *cnt >= 8 {
            *cnt -= 8;
            dst.push((*buf >> *cnt) as u8);
        }
    };

    let mut table: HashMap<(u16, u8), u16> = HashMap::new();
    let mut next_code: u16 = 258;
    let mut code_bits: u32 = 9;
    push_code(CLEAR, code_bits, &mut bit_buf, &mut bit_count, &mut out);

    if let Some((&first, rest)) = data.split_first() {
        let mut prefix = u16::from(first);
        for &b in rest {
            if let Some(&entry) = table.get(&(prefix, b)) {
                prefix = entry;
            } else {
                push_code(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);
                if next_code < 4094 {
                    table.insert((prefix, b), next_code);
                    next_code += 1;
                    // TIFF LZW early-change: encoder is 1 code ahead of decoder, so bump
                    // when `next_code == 2^code_bits` (decoder bumps at `2^code_bits - 1`).
                    if next_code == (1u16 << code_bits) && code_bits < 12 {
                        code_bits += 1;
                    }
                } else {
                    push_code(CLEAR, code_bits, &mut bit_buf, &mut bit_count, &mut out);
                    table.clear();
                    next_code = 258;
                    code_bits = 9;
                }
                prefix = u16::from(b);
            }
        }
        push_code(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);
    }
    push_code(EOI, code_bits, &mut bit_buf, &mut bit_count, &mut out);
    if bit_count > 0 {
        out.push((bit_buf << (8 - bit_count)) as u8);
    }
    out
}
