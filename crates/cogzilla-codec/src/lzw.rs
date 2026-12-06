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

        // The 12-bit batch has a fixed code width and can skip dictionary insertion once full.
        macro_rules! emit_normal {
            ($code:expr, insert: $insert_table:expr, grow_width: $variable_width:expr) => {{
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
                    if $variable_width && next_code == max_code && code_bits < 12 {
                        code_bits += 1;
                        max_code = (1u16 << code_bits) - 1;
                    }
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
                            emit_normal!(c0, insert: false, grow_width: false);
                            emit_normal!(c1, insert: false, grow_width: false);
                            emit_normal!(c2, insert: false, grow_width: false);
                            emit_normal!(c3, insert: false, grow_width: false);
                        } else {
                            emit_normal!(c0, insert: true, grow_width: false);
                            emit_normal!(c1, insert: true, grow_width: false);
                            emit_normal!(c2, insert: true, grow_width: false);
                            emit_normal!(c3, insert: true, grow_width: false);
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
                emit_normal!(code, insert: prev_code != CLEAR_CODE, grow_width: true);
                prev_code = code;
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
mod tests;
