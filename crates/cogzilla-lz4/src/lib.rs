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
mod tests {
    extern crate std;

    use super::*;
    use std::format;
    use std::vec;
    use std::vec::Vec;

    fn push_ext_len(buf: &mut Vec<u8>, mut rest: usize) {
        while rest >= 255 {
            buf.push(255);
            rest -= 255;
        }
        buf.push(rest as u8);
    }

    fn push_literal_only_block(literals: &[u8]) -> Vec<u8> {
        let mut block = Vec::with_capacity(literals.len() + 16);
        let tok_lit = literals.len().min(15);
        block.push((tok_lit << 4) as u8);
        if literals.len() >= 15 {
            push_ext_len(&mut block, literals.len() - 15);
        }
        block.extend_from_slice(literals);
        block
    }

    /// Encode a single-match LZ4 block: `literals`, one match `(offset, match_len)`, then `tail`.
    fn encode_single_match_block(
        literals: &[u8],
        offset: u16,
        match_len: usize,
        tail: &[u8],
    ) -> Vec<u8> {
        assert!(match_len >= MINMATCH);
        let ml_enc = match_len - MINMATCH;
        let mut block = Vec::new();
        block.push(((literals.len().min(15) << 4) | ml_enc.min(15)) as u8);
        if literals.len() >= 15 {
            push_ext_len(&mut block, literals.len() - 15);
        }
        block.extend_from_slice(literals);
        block.extend_from_slice(&offset.to_le_bytes());
        if ml_enc >= 15 {
            push_ext_len(&mut block, ml_enc - 15);
        }
        let tail_tok = tail.len().min(15);
        block.push((tail_tok << 4) as u8);
        if tail.len() >= 15 {
            push_ext_len(&mut block, tail.len() - 15);
        }
        block.extend_from_slice(tail);
        block
    }

    fn expected_single_match(
        literals: &[u8],
        offset: usize,
        match_len: usize,
        tail: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(literals.len() + match_len + tail.len());
        out.extend_from_slice(literals);
        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
        out.extend_from_slice(tail);
        out
    }

    #[test]
    fn decode_error_traits_and_display() {
        let err = DecodeError;
        let copied = err;
        let cloned = err;
        assert_eq!(err, copied);
        assert_eq!(err, cloned);
        assert_eq!(format!("{err}"), "invalid LZ4 block");
        assert_eq!(format!("{err:?}"), "DecodeError");
    }

    #[test]
    fn read_var_len_single_and_multi_byte_boundaries() {
        // Single byte: 0, 1, 254.
        for val in [0u8, 1, 127, 254] {
            let buf = [val];
            let mut ip = 0;
            assert_eq!(read_var_len(&buf, &mut ip, buf.len(), true), Ok(val as usize));
            assert_eq!(ip, 1);
        }

        // 255 + 0 = 255, 255 + 1 = 256, 255 + 254 = 509.
        for tail in [0u8, 1, 254] {
            let buf = [255, tail];
            let mut ip = 0;
            assert_eq!(
                read_var_len(&buf, &mut ip, buf.len(), true),
                Ok(255 + tail as usize)
            );
            assert_eq!(ip, 2);
        }

        // 9 x 255 + 0 (exercises the 8-byte u64::MAX fast path in read_var_len).
        let mut buf = vec![255u8; 9];
        buf.push(0);
        let mut ip = 0;
        assert_eq!(read_var_len(&buf, &mut ip, buf.len(), true), Ok(9 * 255));
        assert_eq!(ip, 10);

        // 17 x 255 + 42 (two 8-byte u64::MAX iterations + remainder).
        let mut buf = vec![255u8; 17];
        buf.push(42);
        let mut ip = 0;
        assert_eq!(
            read_var_len(&buf, &mut ip, buf.len(), true),
            Ok(17 * 255 + 42)
        );
        assert_eq!(ip, 18);
    }

    #[test]
    fn read_var_len_rejects_truncated_and_limit_violations() {
        // Empty input.
        let mut ip = 0;
        assert_eq!(read_var_len(&[], &mut ip, 0, true), Err(DecodeError));
        assert_eq!(read_var_len(&[], &mut ip, 0, false), Err(DecodeError));

        // initial_check = true rejects pos >= ilimit even when byte exists.
        let buf = [5u8];
        let mut ip = 0;
        assert_eq!(read_var_len(&buf, &mut ip, 0, true), Err(DecodeError));

        // initial_check = false still rejects when pos + 1 > ilimit.
        let mut ip = 0;
        assert_eq!(read_var_len(&buf, &mut ip, 0, false), Err(DecodeError));

        // Unterminated 0xFF sequences (short and >= 16 bytes).
        for count in [1usize, 2, 8, 9, 17] {
            let buf = vec![255u8; count];
            let mut ip = 0;
            assert_eq!(read_var_len(&buf, &mut ip, buf.len(), true), Err(DecodeError));
        }

        // Terminator lies past ilimit.
        let buf = [255u8, 255, 10];
        let mut ip = 0;
        assert_eq!(read_var_len(&buf, &mut ip, 2, true), Err(DecodeError));
    }

    #[test]
    fn literal_only_blocks_exact_boundary_lengths() {
        let lengths = [
            0usize, 1, 2, 4, 5, 11, 12, 13, 14, 15, 16, 17, 18, 31, 32, 33, 63, 64, 65, 269, 270,
            271, 524, 525, 526, 2054, 2055, 2056, 2317,
        ];
        for len in lengths {
            let payload: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
            let block = push_literal_only_block(&payload);

            // Exact-capacity output buffer.
            let mut exact = vec![0xAAu8; len];
            assert_eq!(
                decompress_into(&block, &mut exact),
                Ok(len),
                "exact literal-only len={len}"
            );
            assert_eq!(exact, payload, "exact content len={len}");

            // Oversized output buffer (+80 bytes, enters fastloop when len >= 18).
            let mut big = vec![0xBBu8; len + 80];
            assert_eq!(
                decompress_into(&block, &mut big),
                Ok(len),
                "oversized literal-only len={len}"
            );
            assert_eq!(&big[..len], &payload[..], "oversized content len={len}");

            // Undersized output buffer (when len > 0).
            if len > 0 {
                let mut short = vec![0u8; len - 1];
                assert_eq!(
                    decompress_into(&block, &mut short),
                    Err(DecodeError),
                    "undersized literal-only len={len}"
                );
            }
        }
    }

    #[test]
    fn extended_literal_lengths_with_match_fastloop_and_safe_paths() {
        let tail = b"END123456789"; // 12 bytes
        for lit_len in [14usize, 15, 16, 269, 270, 271, 525, 2055, 2317] {
            let lits: Vec<u8> = (0..lit_len).map(|i| ((i * 37 + 7) & 0xFF) as u8).collect();
            let block = encode_single_match_block(&lits, 10, 12, tail);
            let expected = expected_single_match(&lits, 10, 12, tail);

            // Exact capacity (hits safe tail path / Entry::SafeLiteralCopy).
            let mut exact = vec![0xCCu8; expected.len()];
            assert_eq!(
                decompress_into(&block, &mut exact),
                Ok(expected.len()),
                "exact ext lit_len={lit_len}"
            );
            assert_eq!(exact, expected);

            // Slack capacity (stays in fastloop).
            let mut slack = vec![0xDDu8; expected.len() + 128];
            assert_eq!(
                decompress_into(&block, &mut slack),
                Ok(expected.len()),
                "slack ext lit_len={lit_len}"
            );
            assert_eq!(&slack[..expected.len()], &expected[..]);
        }
    }

    #[test]
    fn extended_match_lengths_fastloop_and_safe_paths() {
        let lits: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(13).wrapping_add(5)).collect();
        let tail = b"TAIL_BYTES!!"; // 12 bytes
        for match_len in [4usize, 18, 19, 20, 273, 274, 275, 529, 2059, 2327] {
            for offset in [1u16, 3, 7, 16, 32] {
                let block = encode_single_match_block(&lits, offset, match_len, tail);
                let expected = expected_single_match(&lits, offset as usize, match_len, tail);

                // Exact capacity (exercises SafeMatchCopy & copy_match_general).
                let mut exact = vec![0xEEu8; expected.len()];
                assert_eq!(
                    decompress_into(&block, &mut exact),
                    Ok(expected.len()),
                    "exact offset={offset} match_len={match_len}"
                );
                assert_eq!(exact, expected);

                // Slack capacity (exercises copy_match_fastloop).
                let mut slack = vec![0xFFu8; expected.len() + 128];
                assert_eq!(
                    decompress_into(&block, &mut slack),
                    Ok(expected.len()),
                    "slack offset={offset} match_len={match_len}"
                );
                assert_eq!(&slack[..expected.len()], &expected[..]);
            }
        }
    }

    #[test]
    fn small_offsets_1_to_16_fastloop_and_exact_tail() {
        let tail = b"0123456789AB"; // 12 bytes
        let lengths = [4usize, 5, 8, 15, 16, 17, 18, 23, 24, 25, 31, 32, 33, 47, 48, 49, 100];
        for offset in 1usize..=16 {
            let lits: Vec<u8> = (0..offset).map(|i| (i as u8).wrapping_mul(29).wrapping_add(3)).collect();
            for &match_len in &lengths {
                let block = encode_single_match_block(&lits, offset as u16, match_len, tail);
                let expected = expected_single_match(&lits, offset, match_len, tail);

                let mut exact = vec![0x55u8; expected.len()];
                assert_eq!(
                    decompress_into(&block, &mut exact),
                    Ok(expected.len()),
                    "exact offset={offset} len={match_len}"
                );
                assert_eq!(exact, expected);

                let mut slack = vec![0x66u8; expected.len() + 128];
                assert_eq!(
                    decompress_into(&block, &mut slack),
                    Ok(expected.len()),
                    "slack offset={offset} len={match_len}"
                );
                assert_eq!(&slack[..expected.len()], &expected[..]);
            }
        }

        // Offset 1 >= 1024 threshold (hits `.fill(b)` branch in both fast and exact paths).
        for match_len in [1023usize, 1024, 1025, 2048] {
            let block = encode_single_match_block(&[0x7A], 1, match_len, tail);
            let expected = expected_single_match(&[0x7A], 1, match_len, tail);

            let mut exact = vec![0u8; expected.len()];
            assert_eq!(decompress_into(&block, &mut exact), Ok(expected.len()));
            assert_eq!(exact, expected);

            let mut slack = vec![0u8; expected.len() + 128];
            assert_eq!(decompress_into(&block, &mut slack), Ok(expected.len()));
            assert_eq!(&slack[..expected.len()], &expected[..]);
        }
    }

    #[test]
    fn match_copy_branch_matrix_non_overlapping_and_overlapping() {
        let tail = b"FINAL_12_BYT"; // 12 bytes
        let lits: Vec<u8> = (0..400usize).map(|i| ((i * 53 + 11) & 0xFF) as u8).collect();
        // Covers:
        // - copy_short_match_18: offset in 8..18 vs >= 18 (match_len 4..=18)
        // - copy_match_fastloop: len <= 32 with offset in 16..32 vs >= 32
        // - copy_match_fastloop: len > 32 with offset >= len (len <= 256 padded 32B vs len > 256)
        // - copy_match_fastloop: len > 32 with 16 <= offset < len (overlapping doubling loop)
        let cases = [
            (8u16, 10usize),
            (17, 18),
            (18, 18),
            (20, 24),
            (31, 32),
            (32, 32),
            (64, 32),
            (100, 64),
            (256, 256),
            (300, 257),
            (350, 300),
            (16, 65),
            (23, 130),
            (40, 300),
        ];
        for (offset, match_len) in cases {
            let block = encode_single_match_block(&lits, offset, match_len, tail);
            let expected = expected_single_match(&lits, offset as usize, match_len, tail);

            // Fastloop path (large slack).
            let mut slack = vec![0x99u8; expected.len() + 128];
            assert_eq!(
                decompress_into(&block, &mut slack),
                Ok(expected.len()),
                "fastloop offset={offset} match_len={match_len}"
            );
            assert_eq!(&slack[..expected.len()], &expected[..]);

            // Safe tail path (exact capacity).
            let mut exact = vec![0x88u8; expected.len()];
            assert_eq!(
                decompress_into(&block, &mut exact),
                Ok(expected.len()),
                "exact offset={offset} match_len={match_len}"
            );
            assert_eq!(exact, expected);
        }
    }

    #[test]
    fn exact_lastliterals_and_mflimit_boundaries() {
        // 4 literals + 8-byte match + 5 final literals = 17 bytes output.
        // At oend = 17:
        //   - after literals: cpy = 4 <= oend - MFLIMIT (5)
        //   - after match:    cpy = 12 <= oend - LASTLITERALS (12) -> exact boundary, accepted.
        let valid17 = encode_single_match_block(b"abcd", 4, 8, b"12345");
        let mut out17 = [0u8; 17];
        assert_eq!(decompress_into(&valid17, &mut out17), Ok(17));
        assert_eq!(&out17, b"abcdabcdabcd12345");

        // At oend = 16: after literals passes (4 <= 4), but after match cpy (12) > 16 - 5 (11) -> Err.
        let mut out16 = [0u8; 16];
        assert_eq!(decompress_into(&valid17, &mut out16), Err(DecodeError));

        // 4 literals + 8-byte match + 4 final literals (violates LASTLITERALS = 5 for exact dst).
        let short_tail = encode_single_match_block(b"abcd", 4, 8, b"1234");
        let mut out_short = [0u8; 16];
        assert_eq!(decompress_into(&short_tail, &mut out_short), Err(DecodeError));

        // MFLIMIT = 12 guard: 4 literals + 4-byte match + 5 final literals = 13 bytes output.
        // Capacity 15 fails (4 > 15 - 12 = 3); capacity 16 succeeds (4 <= 16 - 12 = 4) and returns 13.
        let mflimit_blk = encode_single_match_block(b"abcd", 4, 4, b"12345");
        let mut out15 = [0u8; 15];
        assert_eq!(decompress_into(&mflimit_blk, &mut out15), Err(DecodeError));
        let mut out16_ok = [0u8; 16];
        assert_eq!(decompress_into(&mflimit_blk, &mut out16_ok), Ok(13));
        assert_eq!(&out16_ok[..13], b"abcdabcd12345");
    }

    #[test]
    fn malformed_empty_and_zero_capacity() {
        assert_eq!(decompress_into(&[], &mut []), Err(DecodeError));
        assert_eq!(decompress_into(&[], &mut [0u8; 1]), Err(DecodeError));
        assert_eq!(decompress_into(&[], &mut [0u8; 128]), Err(DecodeError));

        assert_eq!(decompress_into(&[0x00], &mut []), Ok(0));
        assert_eq!(decompress_into(&[0x01], &mut []), Err(DecodeError));
        assert_eq!(decompress_into(&[0x10, b'a'], &mut []), Err(DecodeError));
        assert_eq!(decompress_into(&[0x00, 0x00], &mut []), Err(DecodeError));
    }

    #[test]
    fn malformed_truncated_literals_and_lengths() {
        let mut out = [0u8; 256];

        // Claims 5 literals, provides 0, 1, 4.
        assert_eq!(decompress_into(&[0x50], &mut out), Err(DecodeError));
        assert_eq!(decompress_into(&[0x50, b'a'], &mut out), Err(DecodeError));
        assert_eq!(
            decompress_into(&[0x50, b'a', b'b', b'c', b'd'], &mut out),
            Err(DecodeError)
        );

        // Extended literal length token with no length byte.
        assert_eq!(decompress_into(&[0xF0], &mut out), Err(DecodeError));

        // Extended literal length with unterminated 0xFF bytes (short and >= 20 bytes).
        for n in [1usize, 2, 8, 20] {
            let mut bad = vec![0xF0];
            bad.extend(core::iter::repeat_n(0xFF, n));
            assert_eq!(decompress_into(&bad, &mut out), Err(DecodeError));
        }

        // Extended literal length claims 15 + 10 = 25 bytes, only 24 provided.
        let mut bad = vec![0xF0, 10];
        bad.extend(core::iter::repeat_n(b'x', 24));
        assert_eq!(decompress_into(&bad, &mut out), Err(DecodeError));
    }

    #[test]
    fn malformed_truncated_offset_and_match_length() {
        let mut out = [0u8; 256];

        // 4 literals + 1-byte truncated offset (not end of block since 1 extra byte remains).
        assert_eq!(
            decompress_into(&[0x40, b'a', b'b', b'c', b'd', 0x01], &mut out),
            Err(DecodeError)
        );

        // Extended match length with missing length byte (0x4F = 4 lit, 15+ match).
        assert_eq!(
            decompress_into(&[0x4F, b'a', b'b', b'c', b'd', 4, 0], &mut out),
            Err(DecodeError)
        );

        // Extended match length with unterminated 0xFF run in fastloop and safe path.
        for n in [1usize, 4, 16] {
            let mut bad = vec![0x4F, b'a', b'b', b'c', b'd', 4, 0];
            bad.extend(core::iter::repeat_n(0xFF, n));
            assert_eq!(decompress_into(&bad, &mut out), Err(DecodeError));
            assert_eq!(decompress_into(&bad, &mut out[..32]), Err(DecodeError));
        }
    }

    #[test]
    fn malformed_zero_offset_fastloop_and_safe_path() {
        // Zero offset in safe path (small dst) and fastloop (large dst & src >= 18).
        let block = encode_single_match_block(b"abcdefgh", 0, 8, b"0123456789AB");
        assert!(block.len() >= 18);
        let mut small = [0u8; 32];
        let mut large = [0u8; 256];
        assert_eq!(decompress_into(&block, &mut small), Err(DecodeError));
        assert_eq!(decompress_into(&block, &mut large), Err(DecodeError));

        // Zero offset with extended match length.
        let block_ext = encode_single_match_block(b"abcdefgh", 0, 30, b"0123456789AB");
        assert_eq!(decompress_into(&block_ext, &mut large), Err(DecodeError));
    }

    #[test]
    fn malformed_offset_exceeding_output_length() {
        let mut large = [0u8; 256];
        let mut small = [0u8; 32];

        // op == 0, offset == 1 (no literals before match).
        let no_lit = encode_single_match_block(b"", 1, 4, b"0123456789AB");
        assert_eq!(decompress_into(&no_lit, &mut large), Err(DecodeError));
        assert_eq!(decompress_into(&no_lit, &mut small), Err(DecodeError));

        // op == 4, offset == 5, 8, 16, 65535 (covers offset < 8 and offset >= 8 guards).
        for bad_offset in [5u16, 8, 16, 255, u16::MAX] {
            let blk = encode_single_match_block(b"abcd", bad_offset, 6, b"0123456789AB");
            assert_eq!(
                decompress_into(&blk, &mut large),
                Err(DecodeError),
                "fastloop bad_offset={bad_offset}"
            );
            assert_eq!(
                decompress_into(&blk, &mut small),
                Err(DecodeError),
                "safe bad_offset={bad_offset}"
            );

            let blk_ext = encode_single_match_block(b"abcd", bad_offset, 25, b"0123456789AB");
            assert_eq!(
                decompress_into(&blk_ext, &mut large),
                Err(DecodeError),
                "fastloop ext bad_offset={bad_offset}"
            );
        }
    }

    #[test]
    fn malformed_output_buffer_overflow_and_trailing_garbage() {
        // Match + tail overflowing dst by 1 byte.
        let valid = encode_single_match_block(b"abcd", 4, 20, b"0123456789AB");
        let mut exact = vec![0u8; 36];
        assert_eq!(decompress_into(&valid, &mut exact), Ok(36));
        let mut short = vec![0u8; 35];
        assert_eq!(decompress_into(&valid, &mut short), Err(DecodeError));

        // Trailing garbage after a valid literal-only block.
        let mut with_garbage = push_literal_only_block(b"hello");
        with_garbage.push(0x00);
        let mut out = [0u8; 64];
        assert_eq!(decompress_into(&with_garbage, &mut out), Err(DecodeError));

        // Trailing garbage after a valid match + final literals block.
        let mut match_garbage = valid.clone();
        match_garbage.extend_from_slice(&[0x00, 0x01, 0x02]);
        assert_eq!(decompress_into(&match_garbage, &mut out), Err(DecodeError));

        // Block ending right after a match with no final literal sequence.
        let no_final_lits = [0x40, b'a', b'b', b'c', b'd', 4, 0];
        assert_eq!(decompress_into(&no_final_lits, &mut out), Err(DecodeError));
    }

    #[test]
    fn framed_lz4_header_and_all_single_byte_inputs_never_panic() {
        // Standard LZ4 frame magic header (0x184D2204 LE) is not a valid raw block.
        let lz4_frame = [0x04, 0x22, 0x4D, 0x18, 0x64, 0x40, 0xA7, 0x00, 0x00, 0x00, 0x00];
        let mut out = [0u8; 128];
        assert_eq!(decompress_into(&lz4_frame, &mut out), Err(DecodeError));

        // Every possible 1-byte input across multiple buffer sizes.
        for b in 0u8..=255 {
            for cap in [0usize, 1, 4, 16, 64, 128] {
                let mut dst = vec![0u8; cap];
                let res = decompress_into(&[b], &mut dst);
                if cap == 0 {
                    if b == 0 {
                        assert_eq!(res, Ok(0));
                    } else {
                        assert_eq!(res, Err(DecodeError));
                    }
                } else if (b >> 4) == 0 {
                    assert_eq!(res, Ok(0));
                } else {
                    assert_eq!(res, Err(DecodeError));
                }
            }
        }
    }

    #[test]
    fn dirty_buffer_reuse_and_multi_block_slice_decoding() {
        let b1 = push_literal_only_block(b"first-block!");
        let b2 = encode_single_match_block(b"xy", 2, 10, b"12345");
        let b3 = push_literal_only_block(b"");

        let mut shared = [0xDEu8; 64];
        let n1 = decompress_into(&b1, &mut shared[..12]).unwrap();
        assert_eq!(n1, 12);
        assert_eq!(&shared[..12], b"first-block!");

        let n2 = decompress_into(&b2, &mut shared[12..12 + 17]).unwrap();
        assert_eq!(n2, 17);
        assert_eq!(&shared[12..29], b"xyxyxyxyxyxy12345");

        // Adjacent sentinel bytes untouched when decoding into exact sub-slices.
        assert!(shared[29..].iter().all(|&b| b == 0xDE));

        let n3 = decompress_into(&b3, &mut shared[29..29]).unwrap();
        assert_eq!(n3, 0);
        assert_eq!(&shared[..29], b"first-block!xyxyxyxyxyxy12345");
    }
}
