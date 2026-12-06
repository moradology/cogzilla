use crate::CodecError;

const CLEAR_CODE: u16 = 256;
const EOI_CODE: u16 = 257;
const FIRST_CODE: u16 = 258;
const MAX_TABLE: usize = 4096;

/// Reusable thread-local flat-table state for high-throughput MSB-first TIFF LZW decoding.
///
/// Compact 8-byte dictionary entries (`[u64; 4096]` = 32 KiB, 100% L1d-resident on Zen 4 & M5):
/// - Bits `48..64`: decoded string length (`1..=4096`).
/// - If `len <= 6`: bits `0..48` hold the exact 1..6 decoded bytes inline (little-endian),
///   emitted with a single unaligned 8-byte store (zero loads from `out`, zero prefix chasing).
/// - If `len > 6`: bits `0..8` hold `first_byte`, bits `16..48` hold the `u32` byte offset in `out`
///   where this string was previously written, emitted via a linear non-overlapping copy.
/// - In both cases, `entry as u8` is always `first_byte`.
pub struct LzwDecoder {
    entries: [u64; MAX_TABLE],
}

impl std::fmt::Debug for LzwDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LzwDecoder").finish_non_exhaustive()
    }
}

impl LzwDecoder {
    pub fn new() -> Self {
        let mut entries = [0u64; MAX_TABLE];
        for (i, e) in entries.iter_mut().take(256).enumerate() {
            *e = (1u64 << 48) | (i as u64);
        }
        Self { entries }
    }

    /// Decode a TIFF MSB-first (early-change) LZW stream directly into `out`.
    /// Returns the number of decoded bytes written, stopping when the destination is full.
    pub fn decode(&mut self, src: &[u8], out: &mut [u8]) -> Result<usize, CodecError> {
        self.decode_into(src, out, true)
    }

    #[inline(never)]
    pub(super) fn decode_into(
        &mut self,
        src: &[u8],
        out: &mut [u8],
        allow_prefix: bool,
    ) -> Result<usize, CodecError> {
        let src_len = src.len();
        let src_ptr = src.as_ptr();
        let src_bits = src_len * 8;

        let out_len = out.len();
        if out_len > u32::MAX as usize {
            return Err(CodecError::Lzw("LZW output buffer exceeds 4 GiB limit"));
        }
        let excess = |got| {
            if allow_prefix {
                Ok(out_len)
            } else {
                Err(CodecError::SizeMismatch {
                    expected: out_len,
                    got,
                })
            }
        };
        let out_ptr = out.as_mut_ptr();

        let mut bit_pos: usize = 0;
        let mut out_pos: usize = 0;

        let mut code_bits: u32 = 9;
        let mut max_code: u16 = (1u16 << 9) - 1;
        let mut next_code: u16 = FIRST_CODE;
        let mut prev_code: u16 = CLEAR_CODE;
        let mut prev_out_pos: usize = 0;
        let mut prev_entry: u64 = 0;

        let entries = &mut self.entries;

        /// Read a `code_bits`-wide big-endian LZW code from the tail of `src_ptr[..src_len]`.
        ///
        /// # Safety
        /// `src_ptr` must be valid for reads of `src_len` bytes, and `code_bits` must be in `9..=12`.
        #[inline(always)]
        unsafe fn read_code_slow(
            src_ptr: *const u8,
            src_len: usize,
            bit_pos: &mut usize,
            code_bits: u32,
        ) -> Option<u16> {
            let bp = *bit_pos;
            if bp + (code_bits as usize) > src_len * 8 {
                return None;
            }
            let byte_pos = bp >> 3;
            let bit_off = (bp & 7) as u32;
            let mut chunk: u64 = 0;
            let avail = (src_len - byte_pos).min(8);
            for k in 0..avail {
                // SAFETY: `k < avail <= src_len - byte_pos`, so `byte_pos + k < src_len`.
                chunk |= (unsafe { *src_ptr.add(byte_pos + k) } as u64) << (56 - k * 8);
            }
            *bit_pos = bp + (code_bits as usize);
            Some(((chunk << bit_off) >> (64 - code_bits)) as u16)
        }

        // Emit one normal code (`code < next_code && (code & !1) != CLEAR_CODE`) when
        // `prev_code != CLEAR_CODE` is already guaranteed.
        macro_rules! emit_normal_12 {
            ($code:expr, $insert_table:expr) => {{
                // SAFETY: Caller verified `$code < next_code <= MAX_TABLE == entries.len()`.
                let entry = unsafe { *entries.get_unchecked($code as usize) };
                let len = (entry >> 48) as usize;
                let first = entry as u8;
                if len <= 6 {
                    if out_pos + 8 <= out_len {
                        // SAFETY: `out_pos + 8 <= out_len` guarantees 8 writable bytes at `out_ptr.add(out_pos)`.
                        unsafe {
                            (out_ptr.add(out_pos) as *mut u64).write_unaligned(entry.to_le());
                        }
                    } else {
                        let avail = (out_len - out_pos).min(len);
                        let bytes = entry.to_le_bytes();
                        // SAFETY: `avail <= len <= 6 <= 8` and `out_pos + avail <= out_len`; `bytes` is on the stack so ranges do not overlap.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                out_ptr.add(out_pos),
                                avail,
                            );
                        }
                        if avail < len {
                            return excess(out_pos + len);
                        }
                    }
                } else if out_pos + len <= out_len {
                    let off = ((entry >> 16) & 0xFFFF_FFFF) as usize;
                    // SAFETY: Dictionary entry `off..off+len` was previously written before `out_pos` (non-overlapping) and `out_pos + len <= out_len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            out_ptr.add(off),
                            out_ptr.add(out_pos),
                            len,
                        );
                    }
                } else {
                    let avail = out_len - out_pos;
                    let off = ((entry >> 16) & 0xFFFF_FFFF) as usize;
                    // SAFETY: Dictionary entry `off..off+avail` was previously written before `out_pos` (non-overlapping) and `out_pos + avail == out_len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            out_ptr.add(off),
                            out_ptr.add(out_pos),
                            avail,
                        );
                    }
                    return excess(out_pos + len);
                }
                if $insert_table && (next_code as usize) < MAX_TABLE {
                    let prev_len = prev_entry >> 48;
                    let new_entry = if prev_len < 6 {
                        (prev_entry + (1u64 << 48)) | ((first as u64) << (prev_len * 8))
                    } else {
                        ((prev_len + 1) << 48)
                            | ((prev_out_pos as u64) << 16)
                            | (prev_entry & 0xFF)
                    };
                    // SAFETY: `(next_code as usize) < MAX_TABLE == entries.len()`.
                    unsafe { *entries.get_unchecked_mut(next_code as usize) = new_entry };
                    next_code += 1;
                }
                prev_out_pos = out_pos;
                prev_entry = entry;
                out_pos += len;
            }};
        }

        // Fast inner loop: guaranteed `byte_pos + 8 <= src_len` and `out_pos + 16 <= out_len`
        // so bit reading is completely branchless and inline 8-byte stores need zero bounds checks.
        // Crucially, literals `0..256` and dictionary entries `258..next_code` share the EXACT
        // same `entries[code]` fast path, eliminating the 50/50 unpredictable `code < 256` branch
        // misprediction storm on high-entropy `LZW_P1` blocks!
        'main: while (bit_pos >> 3) + 8 <= src_len && out_pos + 16 <= out_len {
            // Specialized 4-code 12-bit batch fast path: 4 * 12 + (<=7) = 55 <= 64 bits, so a
            // single `u64::from_be_bytes` load feeds 4 codes with zero refill branches, constant
            // shifts, and no `code_bits` growth checks.
            if code_bits == 12 && prev_code != CLEAR_CODE {
                while (bit_pos >> 3) + 8 <= src_len && out_pos + 40 <= out_len {
                    let byte_pos = bit_pos >> 3;
                    let bit_off = (bit_pos & 7) as u32;
                    // SAFETY: `byte_pos + 8 <= src_len` guarantees 8 readable bytes at `src_ptr.add(byte_pos)`.
                    let aligned = u64::from_be_bytes(unsafe {
                        (src_ptr.add(byte_pos) as *const [u8; 8]).read_unaligned()
                    }) << bit_off;

                    let c0 = (aligned >> 52) as u16;
                    let c1 = ((aligned >> 40) & 0xFFF) as u16;
                    let c2 = ((aligned >> 28) & 0xFFF) as u16;
                    let c3 = ((aligned >> 16) & 0xFFF) as u16;

                    if c0 < next_code
                        && (c0 & !1) != CLEAR_CODE
                        && c1 < next_code
                        && (c1 & !1) != CLEAR_CODE
                        && c2 < next_code
                        && (c2 & !1) != CLEAR_CODE
                        && c3 < next_code
                        && (c3 & !1) != CLEAR_CODE
                    {
                        if (next_code as usize) == MAX_TABLE {
                            emit_normal_12!(c0, false);
                            emit_normal_12!(c1, false);
                            emit_normal_12!(c2, false);
                            emit_normal_12!(c3, false);
                        } else {
                            emit_normal_12!(c0, true);
                            emit_normal_12!(c1, true);
                            emit_normal_12!(c2, true);
                            emit_normal_12!(c3, true);
                        }
                        prev_code = c3;
                        bit_pos += 48;
                        continue;
                    }
                    break;
                }
                if (bit_pos >> 3) + 8 > src_len || out_pos + 16 > out_len {
                    break 'main;
                }
            }

            let byte_pos = bit_pos >> 3;
            let bit_off = (bit_pos & 7) as u32;
            // SAFETY: Loop guard ensures `byte_pos + 8 <= src_len`, so 8 readable bytes exist at `src_ptr.add(byte_pos)`.
            let chunk = u64::from_be_bytes(unsafe {
                (src_ptr.add(byte_pos) as *const [u8; 8]).read_unaligned()
            });
            let code = ((chunk << bit_off) >> (64 - code_bits)) as u16;
            bit_pos += code_bits as usize;

            if code < next_code && (code & !1) != CLEAR_CODE {
                // SAFETY: `code < next_code <= MAX_TABLE == entries.len()`.
                let entry = unsafe { *entries.get_unchecked(code as usize) };
                let len = (entry >> 48) as usize;
                let first = entry as u8;

                if len <= 6 {
                    if out_pos + 8 <= out_len {
                        // SAFETY: `out_pos + 8 <= out_len` guarantees 8 writable bytes at `out_ptr.add(out_pos)`.
                        unsafe {
                            (out_ptr.add(out_pos) as *mut u64).write_unaligned(entry.to_le());
                        }
                    } else {
                        let avail = (out_len - out_pos).min(len);
                        let bytes = entry.to_le_bytes();
                        // SAFETY: `avail <= len <= 6 <= 8` and `out_pos + avail <= out_len`; `bytes` is on the stack.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                out_ptr.add(out_pos),
                                avail,
                            );
                        }
                        if avail < len {
                            return excess(out_pos + len);
                        }
                    }
                } else if out_pos + len <= out_len {
                    let off = ((entry >> 16) & 0xFFFF_FFFF) as usize;
                    // SAFETY: Dictionary entry `off..off+len` precedes `out_pos` (non-overlapping) and `out_pos + len <= out_len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            out_ptr.add(off),
                            out_ptr.add(out_pos),
                            len,
                        );
                    }
                } else {
                    let avail = out_len - out_pos;
                    let off = ((entry >> 16) & 0xFFFF_FFFF) as usize;
                    // SAFETY: Dictionary entry `off..off+avail` precedes `out_pos` (non-overlapping) and `out_pos + avail == out_len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            out_ptr.add(off),
                            out_ptr.add(out_pos),
                            avail,
                        );
                    }
                    return excess(out_pos + len);
                }

                if prev_code != CLEAR_CODE && (next_code as usize) < MAX_TABLE {
                    let prev_len = prev_entry >> 48;
                    let new_entry = if prev_len < 6 {
                        (prev_entry + (1u64 << 48)) | ((first as u64) << (prev_len * 8))
                    } else {
                        ((prev_len + 1) << 48)
                            | ((prev_out_pos as u64) << 16)
                            | (prev_entry & 0xFF)
                    };
                    // SAFETY: `(next_code as usize) < MAX_TABLE == entries.len()`.
                    unsafe { *entries.get_unchecked_mut(next_code as usize) = new_entry };
                    next_code += 1;
                    if next_code == max_code && code_bits < 12 {
                        code_bits += 1;
                        max_code = (1u16 << code_bits) - 1;
                    }
                }
                prev_out_pos = out_pos;
                prev_entry = entry;
                prev_code = code;
                out_pos += len;
                continue;
            }

            if code == CLEAR_CODE {
                code_bits = 9;
                max_code = (1u16 << 9) - 1;
                next_code = FIRST_CODE;
                prev_code = CLEAR_CODE;
                continue;
            }

            if code == EOI_CODE {
                // Scrub up to 8 bytes past `out_pos` that the previous 8-byte `write_unaligned`
                // fast-path entry may have written (bits 48..64 carry entry length).
                let clear_end = (out_pos + 8).min(out_len);
                out[out_pos..clear_end].fill(0);
                return Ok(out_pos);
            }

            if code == next_code && prev_code != CLEAR_CODE {
                let first = prev_entry as u8;
                let prev_len = prev_entry >> 48;
                let new_len = (prev_len as usize) + 1;
                let new_entry = if prev_len < 6 {
                    (prev_entry + (1u64 << 48)) | ((first as u64) << (prev_len * 8))
                } else {
                    ((prev_len + 1) << 48) | ((out_pos as u64) << 16) | (first as u64)
                };

                if new_len <= 6 {
                    // SAFETY: Main loop guard guarantees `out_pos + 16 <= out_len`, so 8 writable bytes exist at `out_ptr.add(out_pos)`.
                    unsafe {
                        (out_ptr.add(out_pos) as *mut u64).write_unaligned(new_entry.to_le());
                    }
                } else if out_pos + new_len <= out_len {
                    // SAFETY: `prev_out_pos + prev_len <= out_pos` (non-overlapping) and `out_pos + prev_len + 1 <= out_len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            out_ptr.add(prev_out_pos),
                            out_ptr.add(out_pos),
                            prev_len as usize,
                        );
                        *out_ptr.add(out_pos + prev_len as usize) = first;
                    }
                } else {
                    let avail = out_len - out_pos;
                    let copy_prev = avail.min(prev_len as usize);
                    // SAFETY: `prev_out_pos + copy_prev <= out_pos` (non-overlapping) and `out_pos + avail == out_len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            out_ptr.add(prev_out_pos),
                            out_ptr.add(out_pos),
                            copy_prev,
                        );
                        if avail > prev_len as usize {
                            *out_ptr.add(out_pos + prev_len as usize) = first;
                        }
                    }
                    return excess(out_pos + new_len);
                }

                if (next_code as usize) < MAX_TABLE {
                    // SAFETY: `(next_code as usize) < MAX_TABLE == entries.len()`.
                    unsafe { *entries.get_unchecked_mut(next_code as usize) = new_entry };
                    next_code += 1;
                    if next_code == max_code && code_bits < 12 {
                        code_bits += 1;
                        max_code = (1u16 << code_bits) - 1;
                    }
                }
                prev_out_pos = out_pos;
                prev_entry = new_entry;
                prev_code = code;
                out_pos += new_len;
                continue;
            }

            return Err(CodecError::Lzw("out-of-range LZW code"));
        }

        // Tail loop (last <= 8 input bytes or last <= 16 output bytes)
        while bit_pos + (code_bits as usize) <= src_bits && (!allow_prefix || out_pos < out_len) {
            // SAFETY: `src_ptr` is valid for `src_len` bytes and `code_bits` is in `9..=12`.
            let Some(code) = (unsafe { read_code_slow(src_ptr, src_len, &mut bit_pos, code_bits) })
            else {
                break;
            };
            if code == EOI_CODE {
                break;
            }
            if code == CLEAR_CODE {
                code_bits = 9;
                max_code = (1u16 << 9) - 1;
                next_code = FIRST_CODE;
                prev_code = CLEAR_CODE;
                continue;
            }
            if prev_code == CLEAR_CODE && code >= 256 {
                return Err(CodecError::Lzw("first code after CLEAR must be literal"));
            }
            if code < 256 {
                if out_pos == out_len {
                    return excess(out_len + 1);
                }
                // SAFETY: Checked above that `out_pos < out_len`.
                unsafe { *out_ptr.add(out_pos) = code as u8 };
                if prev_code != CLEAR_CODE && (next_code as usize) < MAX_TABLE {
                    let prev_len = prev_entry >> 48;
                    let new_entry = if prev_len < 6 {
                        (prev_entry + (1u64 << 48)) | ((code as u64) << (prev_len * 8))
                    } else {
                        ((prev_len + 1) << 48)
                            | ((prev_out_pos as u64) << 16)
                            | (prev_entry & 0xFF)
                    };
                    // SAFETY: `(next_code as usize) < MAX_TABLE == entries.len()`.
                    unsafe { *entries.get_unchecked_mut(next_code as usize) = new_entry };
                    next_code += 1;
                    if next_code == max_code && code_bits < 12 {
                        code_bits += 1;
                        max_code = (1u16 << code_bits) - 1;
                    }
                }
                prev_out_pos = out_pos;
                prev_entry = (1u64 << 48) | (code as u64);
                prev_code = code;
                out_pos += 1;
            } else if code < next_code {
                // SAFETY: `code < next_code <= MAX_TABLE == entries.len()`.
                let entry = unsafe { *entries.get_unchecked(code as usize) };
                let len = (entry >> 48) as usize;
                let first = entry as u8;
                let avail = (out_len - out_pos).min(len);
                if len <= 6 {
                    let bytes = entry.to_le_bytes();
                    // SAFETY: `avail <= len <= 6 <= 8` and `out_pos + avail <= out_len`; `bytes` is on the stack.
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr.add(out_pos), avail);
                    }
                } else {
                    let off = ((entry >> 16) & 0xFFFF_FFFF) as usize;
                    // SAFETY: Dictionary entry `off..off+avail` precedes `out_pos` (non-overlapping) and `out_pos + avail <= out_len`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(out_ptr.add(off), out_ptr.add(out_pos), avail);
                    }
                }
                if avail < len {
                    return excess(out_pos + len);
                }
                if (next_code as usize) < MAX_TABLE {
                    let prev_len = prev_entry >> 48;
                    let new_entry = if prev_len < 6 {
                        (prev_entry + (1u64 << 48)) | ((first as u64) << (prev_len * 8))
                    } else {
                        ((prev_len + 1) << 48)
                            | ((prev_out_pos as u64) << 16)
                            | (prev_entry & 0xFF)
                    };
                    // SAFETY: `(next_code as usize) < MAX_TABLE == entries.len()`.
                    unsafe { *entries.get_unchecked_mut(next_code as usize) = new_entry };
                    next_code += 1;
                    if next_code == max_code && code_bits < 12 {
                        code_bits += 1;
                        max_code = (1u16 << code_bits) - 1;
                    }
                }
                prev_out_pos = out_pos;
                prev_entry = entry;
                prev_code = code;
                out_pos += len;
            } else if code == next_code {
                let first = prev_entry as u8;
                let prev_len = prev_entry >> 48;
                let new_len = (prev_len as usize) + 1;
                let avail = (out_len - out_pos).min(new_len);
                let copy_prev = avail.min(prev_len as usize);
                // SAFETY: `prev_out_pos + copy_prev <= out_pos` (non-overlapping) and `out_pos + avail <= out_len`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        out_ptr.add(prev_out_pos),
                        out_ptr.add(out_pos),
                        copy_prev,
                    );
                    if avail > prev_len as usize {
                        *out_ptr.add(out_pos + prev_len as usize) = first;
                    }
                }
                if avail < new_len {
                    return excess(out_pos + new_len);
                }
                let new_entry = if prev_len < 6 {
                    (prev_entry + (1u64 << 48)) | ((first as u64) << (prev_len * 8))
                } else {
                    ((prev_len + 1) << 48) | ((out_pos as u64) << 16) | (first as u64)
                };
                if (next_code as usize) < MAX_TABLE {
                    // SAFETY: `(next_code as usize) < MAX_TABLE == entries.len()`.
                    unsafe { *entries.get_unchecked_mut(next_code as usize) = new_entry };
                    next_code += 1;
                    if next_code == max_code && code_bits < 12 {
                        code_bits += 1;
                        max_code = (1u16 << code_bits) - 1;
                    }
                }
                prev_out_pos = out_pos;
                prev_entry = new_entry;
                prev_code = code;
                out_pos += new_len;
            } else {
                return Err(CodecError::Lzw("out-of-range LZW code"));
            }
        }

        let clear_end = (out_pos + 8).min(out_len);
        out[out_pos..clear_end].fill(0);
        Ok(out_pos)
    }
}

impl Default for LzwDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encode a sequence of MSB-first TIFF LZW codes at variable bit widths (9..=12).
    fn pack_lzw_codes(codes: &[(u16, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc: u64 = 0;
        let mut bits: u32 = 0;
        for &(code, width) in codes {
            acc = (acc << width) | (code as u64);
            bits += width as u32;
            while bits >= 8 {
                bits -= 8;
                out.push(((acc >> bits) & 0xFF) as u8);
            }
        }
        if bits > 0 {
            out.push(((acc << (8 - bits)) & 0xFF) as u8);
        }
        // Pad with 16 trailing bytes so `(bit_pos >> 3) + 8 <= src_len` holds in the 12-bit batch loop.
        out.extend_from_slice(&[0u8; 16]);
        out
    }

    #[test]
    fn full_output_allows_control_codes_and_counts_a_dictionary_phrase() {
        let stream =
            |codes: &[u16]| pack_lzw_codes(&codes.iter().map(|&c| (c, 9)).collect::<Vec<_>>());
        let mut dec = LzwDecoder::new();
        let mut out = [0; 1];
        assert_eq!(
            dec.decode_into(&stream(&[65, CLEAR_CODE, EOI_CODE]), &mut out, false)
                .unwrap(),
            1
        );
        assert!(matches!(
            dec.decode_into(&stream(&[65, FIRST_CODE, EOI_CODE]), &mut out, false),
            Err(CodecError::SizeMismatch {
                expected: 1,
                got: 3
            })
        ));
    }

    #[test]
    fn packed_literal_store_has_stream_byte_order() {
        let codes: Vec<_> = [CLEAR_CODE]
            .into_iter()
            .chain(65..=80)
            .chain([EOI_CODE])
            .map(|code| (code, 9))
            .collect();
        let mut dst = [0; 16];
        assert_eq!(
            LzwDecoder::new()
                .decode(&pack_lzw_codes(&codes), &mut dst)
                .unwrap(),
            16
        );
        assert_eq!(&dst, b"ABCDEFGHIJKLMNOP");
    }

    #[test]
    fn lzw_12bit_batch_long_followed_by_short_never_overflows_or_underflows() {
        // Build a valid TIFF LZW stream that reaches 12-bit mode with a long entry (len = 36)
        // and a short entry (len = 2), then emits [long(36), short(2), short(2), short(2)]
        // starting right at `out_pos = out_len - 40` (inside the 4-code 12-bit batch loop).
        // Previously, `c0` advanced `out_pos` to `out_len - 4` and `c1..c3` wrote 8 bytes
        // unaligned past `out_len` (heap OOB write) and could underflow `out_len - out_pos`.
        let mut codes: Vec<(u16, u8)> = Vec::new();
        let mut width: u8 = 9;
        let mut next_code: u16 = 258;
        codes.push((256, width)); // CLEAR

        // First emit a run of 'A' (65) to grow a long dictionary string up to length 36:
        // code 258 = AA (len 2), 259 = AAA (len 3), ..., 292 = A*36 (len 36).
        let mut emitted: usize = 0;
        codes.push((65, width));
        emitted += 1;
        let mut long_code: u16 = 65;
        for _ in 0..35 {
            // Re-emit previous code to grow length by 1, then emit literal 65 to step steadily
            codes.push((long_code, width));
            emitted += long_code.saturating_sub(256).max(1) as usize;
            long_code = next_code;
            next_code += 1;
            if next_code == (1u16 << width) - 1 && width < 12 {
                width += 1;
            }
        }
        // Actually compute exact lengths by decoding into a generous buffer first.
        // Fill table past 2047 so code_bits reaches 12.
        let short_code: u16 = 258; // len 2 ("AA")
        let mut sym: u16 = 0;
        while width < 12 {
            codes.push((sym & 0xFF, width));
            emitted += 1;
            sym = sym.wrapping_add(17);
            next_code += 1;
            if next_code == (1u16 << width) - 1 && width < 12 {
                width += 1;
            }
        }
        // Ensure we are strictly inside 12-bit mode (`width == 12`) with `prev_code != CLEAR`.
        for _ in 0..4 {
            codes.push((66, width));
            emitted += 1;
        }
        // Now measure exact decoded length up to this prefix.
        let mut dec = LzwDecoder::new();
        let mut probe = vec![0u8; emitted + 4096];
        let mut prefix_with_eoi = codes.clone();
        prefix_with_eoi.push((257, width));
        let prefix_len = dec.decode(&pack_lzw_codes(&prefix_with_eoi), &mut probe).unwrap();

        // Append the 4-code 12-bit batch: [long_code (len 36), short_code (2), short_code (2), long_code (36)]
        // Case A: out_len = prefix_len + 40 -> `c0` leaves 4 bytes, `c1` (len 2) leaves 2 bytes,
        // `c2` (len 2) fills to exact `out_len`, `c3` (len 36) hits `avail = 0`.
        // Case B: out_len = prefix_len + 39 -> `c0` leaves 3 bytes, `c1` (len 2) leaves 1 byte,
        // `c2` (len 2) overflows by 1 byte -> must clamp & return Ok(out_len) without OOB write or underflow!
        codes.push((long_code, 12));
        codes.push((short_code, 12));
        codes.push((short_code, 12));
        codes.push((long_code, 12));
        codes.push((257, 12)); // EOI
        let stream = pack_lzw_codes(&codes);

        for extra in [40usize, 39, 38, 37, 41] {
            let mut out = vec![0xCDu8; prefix_len + extra];
            let got = dec.decode(&stream, &mut out).unwrap();
            assert_eq!(got, prefix_len + extra);
            assert!(matches!(dec.decode_into(&stream, &mut out, false),
                Err(CodecError::SizeMismatch { expected, got }) if expected == out.len() && got > expected));
        }
    }

    /// Safe, single-code-at-a-time reference TIFF MSB-first (early-change) LZW decoder.
    fn reference_lzw_decode_single_code(src: &[u8], max_out: usize) -> Result<Vec<u8>, CodecError> {
        let mut dict: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        dict.push(Vec::new()); // 256 = CLEAR
        dict.push(Vec::new()); // 257 = EOI

        let mut out = Vec::new();
        let mut bit_pos: usize = 0;
        let src_bits = src.len() * 8;
        let mut code_bits: u32 = 9;
        let mut prev: Option<Vec<u8>> = None;

        while bit_pos + (code_bits as usize) <= src_bits && out.len() < max_out {
            let mut code: u16 = 0;
            for _ in 0..code_bits {
                let byte = src[bit_pos >> 3];
                let bit = (byte >> (7 - (bit_pos & 7))) & 1;
                code = (code << 1) | (bit as u16);
                bit_pos += 1;
            }
            if code == EOI_CODE {
                break;
            }
            if code == CLEAR_CODE {
                dict.truncate(FIRST_CODE as usize);
                code_bits = 9;
                prev = None;
                continue;
            }
            let entry = if let Some(ref prev_str) = prev {
                if (code as usize) < dict.len() {
                    let s = dict[code as usize].clone();
                    if dict.len() < MAX_TABLE {
                        let mut new_s = prev_str.clone();
                        new_s.push(s[0]);
                        dict.push(new_s);
                    }
                    s
                } else if (code as usize) == dict.len() {
                    let mut s = prev_str.clone();
                    s.push(prev_str[0]);
                    if dict.len() < MAX_TABLE {
                        dict.push(s.clone());
                    }
                    s
                } else {
                    return Err(CodecError::Lzw("out-of-range LZW code"));
                }
            } else {
                if code >= 256 {
                    return Err(CodecError::Lzw("first code after CLEAR must be literal"));
                }
                dict[code as usize].clone()
            };

            let remain = max_out - out.len();
            let take = entry.len().min(remain);
            out.extend_from_slice(&entry[..take]);
            if take < entry.len() {
                break;
            }
            prev = Some(entry);
            if dict.len() == ((1usize << code_bits) - 1) && code_bits < 12 {
                code_bits += 1;
            }
        }
        Ok(out)
    }

    #[test]
    fn lzw_hostile_truncated_corrupt_all_zero_and_all_ff_streams_never_panic_or_oob() {
        let mut dec = LzwDecoder::new();
        let out_sizes = [0usize, 1, 2, 7, 8, 15, 16, 39, 40, 64, 512];

        // 1. Empty and short truncated streams
        let truncated_cases: Vec<Vec<u8>> = vec![
            vec![],
            vec![0x80],
            vec![0x80, 0x00],
            vec![0x80, 0x01, 0x02],
            vec![0x80, 0x20, 0x90, 0x48, 0x24],
            pack_lzw_codes(&[(CLEAR_CODE, 9)]),
            pack_lzw_codes(&[(CLEAR_CODE, 9), (65, 9)]),
        ];
        for src in &truncated_cases {
            for &out_len in &out_sizes {
                let mut out = vec![0xAAu8; out_len];
                match dec.decode(src, &mut out) {
                    Ok(n) => assert!(n <= out_len, "decoded len {n} exceeded out_len {out_len}"),
                    Err(CodecError::Lzw(_)) => {}
                    Err(other) => panic!("unexpected error variant: {other:?}"),
                }
            }
        }

        // 2. All-0x00 and all-0xFF streams across tail-loop and fast-loop lengths
        for &fill in &[0x00u8, 0xFFu8] {
            for &src_len in &[1usize, 2, 7, 8, 15, 16, 64, 512] {
                let src = vec![fill; src_len];
                for &out_len in &out_sizes {
                    let mut out = vec![0x55u8; out_len];
                    match dec.decode(&src, &mut out) {
                        Ok(n) => assert!(n <= out_len),
                        Err(CodecError::Lzw(_)) => {}
                        Err(other) => panic!("unexpected error variant: {other:?}"),
                    }
                }
            }
        }

        // 3. Explicitly corrupt code streams must return Err(CodecError::Lzw) without panicking
        let corrupt_streams = [
            // Non-literal immediately after CLEAR (in fast loop and tail loop)
            pack_lzw_codes(&[(CLEAR_CODE, 9), (258, 9), (EOI_CODE, 9)]),
            pack_lzw_codes(&[(CLEAR_CODE, 9), (400, 9), (EOI_CODE, 9)]),
            // Out-of-range code mid-stream
            pack_lzw_codes(&[(CLEAR_CODE, 9), (65, 9), (66, 9), (500, 9), (EOI_CODE, 9)]),
            // Out-of-range code without CLEAR
            pack_lzw_codes(&[(300, 9), (EOI_CODE, 9)]),
        ];
        for src in &corrupt_streams {
            // With room past any valid prefix literals, the corrupt code must be reached and rejected.
            for &out_len in &[8usize, 32, 256] {
                let mut out = vec![0u8; out_len];
                let res = dec.decode(src, &mut out);
                assert!(
                    matches!(res, Err(CodecError::Lzw(_))),
                    "expected Lzw error for corrupt stream with out_len={out_len}, got {res:?}"
                );
            }
            // With tiny output buffer (1 byte), decoder either stops cleanly at out_len or rejects.
            let mut tiny = [0u8; 1];
            match dec.decode(src, &mut tiny) {
                Ok(n) => assert!(n <= 1),
                Err(CodecError::Lzw(_)) => {}
                Err(other) => panic!("unexpected error variant: {other:?}"),
            }
        }
    }

    #[test]
    fn lzw_max_code_overflow_table_full_and_reset_never_panics() {
        let mut codes: Vec<(u16, u8)> = Vec::new();
        let mut width: u8 = 9;
        let mut next_code: u16 = FIRST_CODE;
        codes.push((CLEAR_CODE, width));
        codes.push((65, width)); // first literal after CLEAR

        // Fill the entire 4096-entry table without CLEAR so `next_code` reaches MAX_TABLE (4096).
        let mut sym: u16 = 0;
        while (next_code as usize) < MAX_TABLE {
            codes.push((sym & 0xFF, width));
            sym = sym.wrapping_add(13);
            next_code += 1;
            if next_code == (1u16 << width) - 1 && width < 12 {
                width += 1;
            }
        }
        assert_eq!(width, 12);
        assert_eq!(next_code as usize, MAX_TABLE);

        // Continue emitting valid 12-bit codes at table-full (exercises `insert_table = false`
        // in both the 4-code 12-bit batch path and the single-code loop), including code 4095.
        for batch in 0..8u16 {
            codes.push((4095, 12));
            codes.push((258 + batch, 12));
            codes.push(((batch * 31) & 0xFF, 12));
            codes.push((4094 - batch, 12));
        }
        // Reset table with CLEAR, emit a few more literals, then EOI.
        codes.push((CLEAR_CODE, 12));
        codes.push((90, 9));
        codes.push((91, 9));
        codes.push((EOI_CODE, 9));

        let stream = pack_lzw_codes(&codes);
        let expected = reference_lzw_decode_single_code(&stream, 65536).unwrap();

        let mut dec = LzwDecoder::new();
        let mut out = vec![0xCDu8; expected.len() + 64];
        let got = dec.decode(&stream, &mut out).unwrap();
        assert_eq!(got, expected.len());
        assert_eq!(&out[..got], expected.as_slice());

        // Also test truncated output when table is full.
        let trunc_len = expected.len().saturating_sub(17);
        let mut trunc_out = vec![0xCDu8; trunc_len];
        let got_trunc = dec.decode(&stream, &mut trunc_out).unwrap();
        assert_eq!(got_trunc, trunc_len);
        assert_eq!(trunc_out.as_slice(), &expected[..trunc_len]);
    }

    #[test]
    fn lzw_deterministic_pseudorandom_streams_never_panic_or_oob() {
        let mut dec = LzwDecoder::new();
        let mut state: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
        let next_u8 = |s: &mut u64| -> u8 {
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            (*s & 0xFF) as u8
        };

        for case in 0..256usize {
            let src_len = 1 + ((case * 37) % 512);
            let mut src = Vec::with_capacity(src_len + 2);
            // Prefix half the streams with a 9-bit CLEAR code (0x80, 0x00) so decoding
            // enters the main table-building loop instead of failing on the very first code.
            if case % 2 == 0 {
                src.push(0x80);
                src.push(0x00);
            }
            for _ in 0..src_len {
                src.push(next_u8(&mut state));
            }
            for &out_len in &[0usize, 1, 7, 16, 40, 256, 2048] {
                let mut out = vec![0xEEu8; out_len];
                match dec.decode(&src, &mut out) {
                    Ok(n) => assert!(n <= out_len, "case={case} n={n} > out_len={out_len}"),
                    Err(CodecError::Lzw(_)) => {}
                    Err(other) => panic!("case={case} unexpected error: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn lzw_12bit_batch_path_matches_single_code_reference() {
        // Build a rich TIFF LZW stream that exercises:
        // - 9 -> 10 -> 11 -> 12 bit-width transitions
        // - inline entries (len <= 6) and long out-of-line entries (len > 6)
        // - KwKwK (`code == next_code`) codes
        // - 4-code 12-bit batch fast path both while inserting (`next_code < 4096`) and full (`next_code == 4096`)
        // - mid-stream CLEAR reset and re-entry into 12-bit batch mode
        let mut codes: Vec<(u16, u8)> = Vec::new();
        let mut width: u8 = 9;
        let mut next_code: u16 = FIRST_CODE;
        codes.push((CLEAR_CODE, width));
        codes.push((b'A' as u16, width));

        // Grow long strings via repeated 'A' runs (produces len 2..=25 entries + KwKwK)
        let mut prev_run_code: u16 = b'A' as u16;
        for step in 0..24u16 {
            // Alternate direct emission and KwKwK (`next_code`) to exercise both paths.
            if step % 3 == 1 {
                codes.push((next_code, width));
                prev_run_code = next_code;
            } else {
                codes.push((prev_run_code, width));
                prev_run_code = next_code;
            }
            next_code += 1;
            if next_code == (1u16 << width) - 1 && width < 12 {
                width += 1;
            }
        }
        let long_code_a = 270u16; // len > 6
        let short_code_a = 258u16; // len == 2

        // Advance into 12-bit mode with varied literals
        let mut sym: u16 = 0;
        while width < 12 {
            codes.push((sym & 0xFF, width));
            sym = sym.wrapping_add(29);
            next_code += 1;
            if next_code == (1u16 << width) - 1 && width < 12 {
                width += 1;
            }
        }

        // Emit many 4-code 12-bit batches mixing literals, inline entries (len 2..=6),
        // and long entries (len > 6) while `next_code` climbs from 2047 all the way to 4096+.
        let mut i = 0u16;
        while i < 600 {
            let c0 = long_code_a + (i % 5);
            let c1 = short_code_a + (i % 4);
            let c2 = i.wrapping_mul(53) & 0xFF;
            let c3 = 260 + (i % 12);
            codes.push((c0, 12));
            codes.push((c1, 12));
            codes.push((c2, 12));
            codes.push((c3, 12));
            next_code = (next_code + 4).min(MAX_TABLE as u16);
            i += 1;
        }
        assert_eq!(next_code as usize, MAX_TABLE);

        // Emit a CLEAR mid-stream and a small 9-bit suffix, then EOI.
        codes.push((CLEAR_CODE, 12));
        codes.push((b'X' as u16, 9));
        codes.push((b'Y' as u16, 9));
        codes.push((258, 9)); // "XY"
        codes.push((EOI_CODE, 9));

        let stream = pack_lzw_codes(&codes);
        let expected = reference_lzw_decode_single_code(&stream, 1 << 20).unwrap();
        assert!(expected.len() > 8000, "expected substantial 12-bit decoded stream");

        let mut dec = LzwDecoder::new();
        // Exact buffer size
        let mut out_exact = vec![0xABu8; expected.len()];
        let got_exact = dec.decode_into(&stream, &mut out_exact, false).unwrap();
        assert_eq!(got_exact, expected.len());
        assert_eq!(out_exact, expected);

        // Generous buffer size (also verifies trailing 8-byte scrub leaves decoded prefix intact)
        let mut out_large = vec![0xCDu8; expected.len() + 64];
        let got_large = dec.decode(&stream, &mut out_large).unwrap();
        assert_eq!(got_large, expected.len());
        assert_eq!(&out_large[..got_large], expected.as_slice());

        // Truncated output sizes right across batch boundaries
        for trunc in [1usize, 15, 16, 39, 40, 41, expected.len() / 2, expected.len() - 1] {
            let mut out_trunc = vec![0xEFu8; trunc];
            let got_trunc = dec.decode(&stream, &mut out_trunc).unwrap();
            assert_eq!(got_trunc, trunc);
            assert_eq!(out_trunc.as_slice(), &expected[..trunc]);
        }
    }
}
