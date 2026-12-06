#![no_std]
#![forbid(unsafe_code)]

//! Pure safe-Rust (`#![forbid(unsafe_code)]`, `#![no_std]`) raw LZ4 block decoder
//! matching `lz4` 1.10.0 `LZ4_decompress_safe` acceptance rules 1:1.
//!
//! # Format & Usage Notes
//!
//! - Decodes **raw LZ4 blocks** (not the framed `.lz4` stream container format). Callers pass the
//!   compressed block slice `src` and a pre-sized output buffer `dst` large enough to hold the
//!   expected uncompressed payload.
//! - Zero dependencies, zero heap allocations, and no `unsafe` code.
//! - Main public items: [`decompress_into`] and [`DecodeError`].
//!
//! # Example
//!
//! Decode a literal-only block, a back-reference match block, and verify invalid input returns
//! [`DecodeError`]:
//!
//! ```
//! use cogzilla_lz4::{DecodeError, decompress_into};
//!
//! // Literal-only LZ4 block encoding b"hello" (token 0x50 = 5 literals, 0 match).
//! let literal_block = [0x50, b'h', b'e', b'l', b'l', b'o'];
//! let mut out = [0u8; 5];
//! let n = decompress_into(&literal_block, &mut out)?;
//! assert_eq!(&out[..n], b"hello");
//!
//! // Back-reference block: 4 literals ("abcd"), overlapping 8-byte match at offset 4,
//! // followed by 5 trailing literals ("!done") -> 17 bytes from 13 compressed bytes.
//! let match_block = [
//!     0x44, b'a', b'b', b'c', b'd', 4, 0, // 4 literals + 8-byte match at offset 4
//!     0x50, b'!', b'd', b'o', b'n', b'e', // final 5 literals
//! ];
//! let mut decoded = [0u8; 17];
//! let n = decompress_into(&match_block, &mut decoded)?;
//! assert_eq!(&decoded[..n], b"abcdabcdabcd!done");
//!
//! // Truncated or malformed blocks are rejected with DecodeError.
//! assert_eq!(decompress_into(&[0x50, b'h'], &mut out), Err(DecodeError));
//! # Ok::<(), DecodeError>(())
//! ```

/// The input is not a valid LZ4 block for this output buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeError;

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("invalid LZ4 block")
    }
}

const MINMATCH: usize = 4;
const LASTLITERALS: usize = 5;
const MFLIMIT: usize = 12;
const FASTLOOP_SAFE_DISTANCE: usize = 64;
const ML_BITS: u32 = 4;
const ML_MASK: usize = (1 << ML_BITS) - 1;
const RUN_MASK: usize = (1 << (8 - ML_BITS)) - 1;

/// Read a variable-length extension starting at `src[*ip..]`.
#[inline(always)]
fn read_var_len(
    src: &[u8],
    ip: &mut usize,
    ilimit: usize,
    initial_check: bool,
) -> Result<usize, DecodeError> {
    let mut pos = *ip;
    if initial_check && pos >= ilimit {
        return Err(DecodeError);
    }
    let Some(&first) = src.get(pos) else {
        return Err(DecodeError);
    };
    pos += 1;
    let mut length = first as usize;
    if pos > ilimit {
        return Err(DecodeError);
    }
    if first != 255 {
        *ip = pos;
        return Ok(length);
    }

    while pos + 8 <= ilimit {
        if let Some(chunk) = src.get(pos..pos + 8) {
            let word = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            if word == u64::MAX {
                pos += 8;
                length = length.wrapping_add(8 * 255);
                if core::mem::size_of::<usize>() < 8 && length > usize::MAX / 2 {
                    return Err(DecodeError);
                }
                continue;
            }
        }
        break;
    }

    loop {
        let Some(&s) = src.get(pos) else {
            return Err(DecodeError);
        };
        pos += 1;
        length = length.wrapping_add(s as usize);
        if pos > ilimit {
            return Err(DecodeError);
        }
        if core::mem::size_of::<usize>() < 8 && length > usize::MAX / 2 {
            return Err(DecodeError);
        }
        if s != 255 {
            break;
        }
    }
    *ip = pos;
    Ok(length)
}

/// Write a repeating 8-byte pattern into `dst[op..op + padded_len]` in 32-byte steps
/// using pure register-word `u64` stores (zero `[u8; 32]` shadow-stack spill in WASM,
/// auto-vectorizes to `v128.store` / `movdqu` / `vmovdqu`).
/// Caller guarantees `op + length <= dst.len() - 32`.
#[inline(always)]
fn wild_fill_pat8_32(dst: &mut [u8], op: usize, length: usize, pat8: u64) {
    let p = pat8.to_ne_bytes();
    let padded = (length + 31) & !31;
    if let Some(out) = dst.get_mut(op..op + padded) {
        let (chunks, _) = out.as_chunks_mut::<32>();
        for c in chunks {
            c[0..8].copy_from_slice(&p);
            c[8..16].copy_from_slice(&p);
            c[16..24].copy_from_slice(&p);
            c[24..32].copy_from_slice(&p);
        }
    }
}

/// Write a repeating 8-byte pattern into `dst[op..op + 16]` using two register-word stores.
#[inline(always)]
fn wild_fill_pat8_16(dst: &mut [u8], op: usize, pat8: u64) {
    let p = pat8.to_ne_bytes();
    if let Some(d16) = dst.get_mut(op..op + 16) {
        d16[0..8].copy_from_slice(&p);
        d16[8..16].copy_from_slice(&p);
    }
}

/// Exact-length repeating 8-byte pattern fill (for tail path without slack).
#[inline(always)]
fn exact_fill_pat8(out: &mut [u8], pat8: u64) {
    let p = pat8.to_ne_bytes();
    let (chunks, rem) = out.as_chunks_mut::<32>();
    for c in chunks {
        c[0..8].copy_from_slice(&p);
        c[8..16].copy_from_slice(&p);
        c[16..24].copy_from_slice(&p);
        c[24..32].copy_from_slice(&p);
    }
    let (chunks8, rem8) = rem.as_chunks_mut::<8>();
    for c in chunks8 {
        *c = p;
    }
    for (d, &s) in rem8.iter_mut().zip(p.iter()) {
        *d = s;
    }
}

/// Fast-loop small-offset match copier (`offset < 16`, >= 64 bytes slack after `op + length`).
#[inline(always)]
fn copy_small_offset_fast(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    match offset {
        2 => {
            let Some(p) = dst.get(op - 2..op) else { return };
            let p2 = u16::from_ne_bytes([p[0], p[1]]) as u64;
            let p8 = p2.wrapping_mul(0x0001_0001_0001_0001u64);
            if length <= 16 {
                wild_fill_pat8_16(dst, op, p8);
            } else {
                wild_fill_pat8_32(dst, op, length, p8);
            }
        }
        1 => {
            let b = dst[op - 1];
            if length < 1024 {
                let p8 = (b as u64).wrapping_mul(0x0101_0101_0101_0101u64);
                if length <= 16 {
                    wild_fill_pat8_16(dst, op, p8);
                } else {
                    wild_fill_pat8_32(dst, op, length, p8);
                }
            } else {
                dst[op..op + length].fill(b);
            }
        }
        4 => {
            let Some(p) = dst.get(op - 4..op) else { return };
            let p4 = u32::from_ne_bytes([p[0], p[1], p[2], p[3]]) as u64;
            let p8 = p4 | (p4 << 32);
            if length <= 16 {
                wild_fill_pat8_16(dst, op, p8);
            } else {
                wild_fill_pat8_32(dst, op, length, p8);
            }
        }
        8 => {
            let Some(p) = dst.get(op - 8..op) else { return };
            let p8 = u64::from_ne_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]);
            if length <= 16 {
                wild_fill_pat8_16(dst, op, p8);
            } else {
                wild_fill_pat8_32(dst, op, length, p8);
            }
        }
        0 => {
            dst[op..op + length].fill(0);
        }
        3 => {
            // 3 register words = 24 bytes (8 copies of the 3-byte period), ZERO stack array!
            let Some(p) = dst.get(op - 3..op) else { return };
            let (b0, b1, b2) = (p[0], p[1], p[2]);
            let w0 = [b0, b1, b2, b0, b1, b2, b0, b1];
            let w1 = [b2, b0, b1, b2, b0, b1, b2, b0];
            let w2 = [b1, b2, b0, b1, b2, b0, b1, b2];
            let padded = length.div_ceil(24) * 24;
            if let Some(out) = dst.get_mut(op..op + padded) {
                let (chunks, _) = out.as_chunks_mut::<24>();
                for c in chunks {
                    c[0..8].copy_from_slice(&w0);
                    c[8..16].copy_from_slice(&w1);
                    c[16..24].copy_from_slice(&w2);
                }
            }
        }
        _ => {
            copy_small_offset_exact(dst, op, offset, length);
        }
    }
}

/// Exact-length small-offset match copier (tail path without slack).
#[inline(always)]
fn copy_small_offset_exact(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    let end = op + length;
    match offset {
        0 => {
            dst[op..end].fill(0);
        }
        1 => {
            let b = dst[op - 1];
            if length < 1024 {
                let p8 = (b as u64).wrapping_mul(0x0101_0101_0101_0101u64);
                exact_fill_pat8(&mut dst[op..end], p8);
            } else {
                dst[op..end].fill(b);
            }
        }
        2 => {
            let p2 = u16::from_ne_bytes([dst[op - 2], dst[op - 1]]) as u64;
            let p8 = p2.wrapping_mul(0x0001_0001_0001_0001u64);
            exact_fill_pat8(&mut dst[op..end], p8);
        }
        4 => {
            let p4 = u32::from_ne_bytes([dst[op - 4], dst[op - 3], dst[op - 2], dst[op - 1]]) as u64;
            let p8 = p4 | (p4 << 32);
            exact_fill_pat8(&mut dst[op..end], p8);
        }
        8 => {
            let p8 = u64::from_ne_bytes([
                dst[op - 8],
                dst[op - 7],
                dst[op - 6],
                dst[op - 5],
                dst[op - 4],
                dst[op - 3],
                dst[op - 2],
                dst[op - 1],
            ]);
            exact_fill_pat8(&mut dst[op..end], p8);
        }
        3 => {
            let (b0, b1, b2) = (dst[op - 3], dst[op - 2], dst[op - 1]);
            let w0 = [b0, b1, b2, b0, b1, b2, b0, b1];
            let w1 = [b2, b0, b1, b2, b0, b1, b2, b0];
            let w2 = [b1, b2, b0, b1, b2, b0, b1, b2];
            let out = &mut dst[op..end];
            let (chunks, rem) = out.as_chunks_mut::<24>();
            for c in chunks {
                c[0..8].copy_from_slice(&w0);
                c[8..16].copy_from_slice(&w1);
                c[16..24].copy_from_slice(&w2);
            }
            let pat = [b0, b1, b2];
            for (i, d) in rem.iter_mut().enumerate() {
                *d = pat[i % 3];
            }
        }
        _ => {
            let mut copied = offset.min(length);
            {
                let (left, right) = dst.split_at_mut(op);
                let src_start = op - offset;
                right[..copied].copy_from_slice(&left[src_start..src_start + copied]);
            }
            while copied < length {
                let step = copied.min(length - copied);
                let (left, right) = dst.split_at_mut(op + copied);
                right[..step].copy_from_slice(&left[op..op + step]);
                copied += step;
            }
        }
    }
}

/// Fast inline 18-byte speculative match copy for `offset >= 8`.
#[inline(always)]
fn copy_short_match_18(dst: &mut [u8], op: usize, offset: usize) {
    let match_pos = op - offset;
    if offset >= 18 {
        let (left, right) = dst.split_at_mut(op);
        if let (Some(src18), Some(dst18)) = (
            left.get(match_pos..match_pos + 18),
            right.get_mut(..18),
        ) {
            dst18[0..16].copy_from_slice(&src18[0..16]);
            dst18[16..18].copy_from_slice(&src18[16..18]);
        }
        return;
    }
    {
        let (left, right) = dst.split_at_mut(op);
        if let (Some(s8), Some(d8)) = (
            left.get(match_pos..match_pos + 8),
            right.get_mut(..8),
        ) {
            d8.copy_from_slice(s8);
        }
    }
    {
        let (left, right) = dst.split_at_mut(op + 8);
        if let (Some(s8), Some(d8)) = (
            left.get(match_pos + 8..match_pos + 16),
            right.get_mut(..8),
        ) {
            d8.copy_from_slice(s8);
        }
    }
    {
        let (left, right) = dst.split_at_mut(op + 16);
        if let (Some(s2), Some(d2)) = (
            left.get(match_pos + 16..match_pos + 18),
            right.get_mut(..2),
        ) {
            d2.copy_from_slice(s2);
        }
    }
}

/// Fast-loop match copier (`op + length < dst.len() - FASTLOOP_SAFE_DISTANCE`).
#[inline(always)]
fn copy_match_fastloop(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    if offset < 16 {
        copy_small_offset_fast(dst, op, offset, length);
        return;
    }
    let match_pos = op - offset;
    if length <= 32 {
        if offset >= 32 {
            let (left, right) = dst.split_at_mut(op);
            if let (Some(s32), Some(d32)) = (
                left.get(match_pos..match_pos + 32),
                right.get_mut(..32),
            ) {
                d32[0..16].copy_from_slice(&s32[0..16]);
                d32[16..32].copy_from_slice(&s32[16..32]);
                return;
            }
        }
        {
            let (left, right) = dst.split_at_mut(op);
            if let (Some(s16), Some(d16)) = (
                left.get(match_pos..match_pos + 16),
                right.get_mut(..16),
            ) {
                d16.copy_from_slice(s16);
            }
        }
        {
            let (left, right) = dst.split_at_mut(op + 16);
            if let (Some(s16), Some(d16)) = (
                left.get(match_pos + 16..match_pos + 32),
                right.get_mut(..16),
            ) {
                d16.copy_from_slice(s16);
            }
        }
        return;
    }
    if offset >= length {
        let (history, tail) = dst.split_at_mut(op);
        if length <= 256 {
            let padded = (length + 31) & !31;
            if let (Some(s), Some(d)) = (
                history.get(match_pos..match_pos + padded),
                tail.get_mut(..padded),
            ) {
                let (sc, _) = s.as_chunks::<32>();
                let (dc, _) = d.as_chunks_mut::<32>();
                for (dst_c, src_c) in dc.iter_mut().zip(sc.iter()) {
                    dst_c[0..16].copy_from_slice(&src_c[0..16]);
                    dst_c[16..32].copy_from_slice(&src_c[16..32]);
                }
                return;
            }
        }
        tail[..length].copy_from_slice(&history[match_pos..match_pos + length]);
        return;
    }
    let mut copied = offset;
    {
        let (history, tail) = dst.split_at_mut(op);
        tail[..offset].copy_from_slice(&history[match_pos..match_pos + offset]);
    }
    while copied < length {
        let step = copied.min(length - copied);
        let (left, right) = dst.split_at_mut(op + copied);
        right[..step].copy_from_slice(&left[op..op + step]);
        copied += step;
    }
}

/// Exact-length match copier (safe tail path).
#[inline(always)]
fn copy_match_general(dst: &mut [u8], op: usize, offset: usize, length: usize) {
    if offset < 16 {
        copy_small_offset_exact(dst, op, offset, length);
        return;
    }
    if offset >= length {
        let (history, tail) = dst.split_at_mut(op);
        let src_start = op - offset;
        tail[..length].copy_from_slice(&history[src_start..src_start + length]);
        return;
    }
    let mut copied = offset;
    {
        let (history, tail) = dst.split_at_mut(op);
        let src_start = op - offset;
        tail[..offset].copy_from_slice(&history[src_start..src_start + offset]);
    }
    while copied < length {
        let step = copied.min(length - copied);
        let (left, right) = dst.split_at_mut(op + copied);
        right[..step].copy_from_slice(&left[op..op + step]);
        copied += step;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    Token,
    SafeLiteralCopy,
    SafeMatchCopy,
}

/// Decode a raw LZ4 block `src` into `dst`, returning the number of decompressed bytes written.
///
/// Matches `lz4` 1.10.0 `LZ4_decompress_safe` acceptance rules 1:1, including end-of-block
/// literal constraints (`LASTLITERALS = 5`, `MFLIMIT = 12`). This function expects a raw LZ4
/// block, not an LZ4 frame container.
///
/// # Errors
///
/// Returns [`DecodeError`] if `src` is empty (except `[0]` for an empty output), truncated,
/// contains an out-of-bounds back-reference offset, violates LZ4 end-of-block rules, or
/// decompresses to more bytes than `dst.len()`.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    let iend = src.len();
    let oend = dst.len();

    if oend == 0 {
        return if iend == 1 && src[0] == 0 {
            Ok(0)
        } else {
            Err(DecodeError)
        };
    }
    if iend == 0 {
        return Err(DecodeError);
    }

    let mut ip: usize = 0;
    let mut op: usize = 0;
    let mut token: usize = 0;
    let mut length: usize = 0;
    let mut offset: usize = 0;
    let mut entry = Entry::Token;

    let iend_minus_15 = iend.saturating_sub(RUN_MASK);
    let iend_minus_4 = iend.saturating_sub(LASTLITERALS - 1);

    if oend >= FASTLOOP_SAFE_DISTANCE && iend >= 18 {
        let fast_oend = oend - FASTLOOP_SAFE_DISTANCE;
        let fast_iend = iend - 18;
        let lit_oend = oend - 32;
        let lit_iend = iend.saturating_sub(32);

        'fast: while op < fast_oend && ip <= fast_iend {
            let in_win: &[u8; 18] = (&src[ip..ip + 18]).try_into().unwrap();
            token = in_win[0] as usize;
            let lit_len = token >> ML_BITS;

            if lit_len != RUN_MASK {
                dst[op..op + 16].copy_from_slice(&in_win[1..17]);
                offset = u16::from_le_bytes([in_win[1 + lit_len], in_win[2 + lit_len]]) as usize;
                ip += 1 + lit_len + 2;
                op += lit_len;
            } else {
                ip += 1;
                length = RUN_MASK;
                let addl = read_var_len(src, &mut ip, iend_minus_15, true)?;
                length = length.wrapping_add(addl);
                if op.checked_add(length).is_none() || ip.checked_add(length).is_none() {
                    return Err(DecodeError);
                }
                if op + length > lit_oend || ip + length > lit_iend {
                    entry = Entry::SafeLiteralCopy;
                    break 'fast;
                }
                dst[op..op + length].copy_from_slice(&src[ip..ip + length]);
                ip += length;
                op += length;
                offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
                ip += 2;
            }

            length = token & ML_MASK;
            if length != ML_MASK {
                length += MINMATCH;
                if op + length >= fast_oend {
                    entry = Entry::SafeMatchCopy;
                    break 'fast;
                }
                if offset >= 8 && offset <= op {
                    copy_short_match_18(dst, op, offset);
                    op += length;
                    continue 'fast;
                }
            } else {
                let addl = read_var_len(src, &mut ip, iend_minus_4, false)?;
                length = length.wrapping_add(addl).wrapping_add(MINMATCH);
                if op.checked_add(length).is_none() {
                    return Err(DecodeError);
                }
                if op + length >= fast_oend {
                    entry = Entry::SafeMatchCopy;
                    break 'fast;
                }
            }

            if offset == 0 || offset > op {
                return Err(DecodeError);
            }
            copy_match_fastloop(dst, op, offset, length);
            op += length;
        }
    }

    // Safe tail loop: exact LZ4 1.10.0 boundary semantics.
    'safe: loop {
        'smc: {
            'cm: {
                'lit: {
                    match entry {
                        Entry::Token => {}
                        Entry::SafeLiteralCopy => {
                            entry = Entry::Token;
                            break 'lit;
                        }
                        Entry::SafeMatchCopy => {
                            entry = Entry::Token;
                            break 'smc;
                        }
                    }

                    let Some(&t) = src.get(ip) else {
                        return Err(DecodeError);
                    };
                    ip += 1;
                    token = t as usize;
                    length = token >> ML_BITS;

                    if length != RUN_MASK && iend > 16 && ip < iend - 16 && oend >= 32 && op <= oend - 32 {
                        dst[op..op + 16].copy_from_slice(&src[ip..ip + 16]);
                        op += length;
                        ip += length;

                        length = token & ML_MASK;
                        offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
                        ip += 2;

                        if length != ML_MASK && offset >= 8 && offset <= op {
                            copy_short_match_18(dst, op, offset);
                            op += length + MINMATCH;
                            continue 'safe;
                        }
                        break 'cm;
                    }

                    if length == RUN_MASK {
                        let addl = read_var_len(src, &mut ip, iend_minus_15, true)?;
                        length = length.wrapping_add(addl);
                        if op.checked_add(length).is_none() || ip.checked_add(length).is_none() {
                            return Err(DecodeError);
                        }
                    }
                }
                let cpy = op.wrapping_add(length);
                if cpy > oend.saturating_sub(MFLIMIT)
                    || ip.wrapping_add(length) > iend.saturating_sub(2 + 1 + LASTLITERALS)
                    || oend < MFLIMIT
                    || iend < 2 + 1 + LASTLITERALS
                {
                    if ip.wrapping_add(length) != iend || cpy > oend {
                        return Err(DecodeError);
                    }
                    dst[op..cpy].copy_from_slice(&src[ip..ip + length]);
                    op = cpy;
                    break 'safe;
                } else {
                    dst[op..cpy].copy_from_slice(&src[ip..ip + length]);
                    ip += length;
                    op = cpy;
                }

                offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
                ip += 2;
                length = token & ML_MASK;
            }
            if length == ML_MASK {
                let addl = read_var_len(src, &mut ip, iend_minus_4, false)?;
                length = length.wrapping_add(addl);
                if op.checked_add(length).is_none() {
                    return Err(DecodeError);
                }
            }
            length = length.wrapping_add(MINMATCH);
        }
        if offset == 0 || offset > op {
            return Err(DecodeError);
        }
        let Some(cpy) = op.checked_add(length) else {
            return Err(DecodeError);
        };
        if oend < LASTLITERALS || cpy > oend - LASTLITERALS {
            return Err(DecodeError);
        }
        copy_match_general(dst, op, offset, length);
        op = cpy;
    }

    Ok(op)
}

#[cfg(test)]
mod tests;
