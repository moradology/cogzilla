//! A port of lz4 1.10.0's `LZ4_decompress_generic` (lib/lz4.c) specialised to
//! `LZ4_decompress_safe`: full decoding (`decode_full_block`), no dictionary
//! (`dict == noDict`, `lowPrefix == dst`, `dictSize == 0`, so `checkOffset` is true),
//! end on input size, `LZ4_FAST_DEC_LOOP == 1`.
//!
//! Names follow the C source. Comments of the form `// C: ...` quote the line being ported.
#![no_std]
#![deny(unsafe_op_in_unsafe_fn)]

use core::ptr;

/// The input is not a valid LZ4 block for this output buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeError;

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("invalid LZ4 block")
    }
}

const MINMATCH: usize = 4;
const WILDCOPYLENGTH: usize = 8;
const LASTLITERALS: usize = 5;
const MFLIMIT: usize = 12;
const MATCH_SAFEGUARD_DISTANCE: usize = (2 * WILDCOPYLENGTH) - MINMATCH; // 12
const FASTLOOP_SAFE_DISTANCE: usize = 64;
const ML_BITS: u32 = 4;
const ML_MASK: usize = (1 << ML_BITS) - 1;
const RUN_BITS: u32 = 8 - ML_BITS;
const RUN_MASK: usize = (1 << RUN_BITS) - 1;

// C: static const unsigned inc32table[8] = {0, 1, 2,  1,  0,  4, 4, 4};
//    static const int      dec64table[8] = {0, 0, 0, -1, -4,  1, 2, 3};
const INC32TABLE: [usize; 8] = [0, 1, 2, 1, 0, 4, 4, 4];
const DEC64TABLE: [isize; 8] = [0, 0, 0, -1, -4, 1, 2, 3];

/// The largest constant C subtracts from an end pointer (`oend - FASTLOOP_SAFE_DISTANCE`).
/// Limit pointers such as `oend - 64` and `iend - 32` are compared, never dereferenced; they
/// are computed with wrapping arithmetic and compare correctly only if the buffer's start
/// address is at least this large (see `decompress_into`).
const MAX_END_SUBTRAHEND: usize = FASTLOOP_SAFE_DISTANCE;

// `LZ4_memcpy(d, s, N)` is `__builtin_memcpy`: the ranges must not overlap. Its Rust
// equivalent is `ptr::copy_nonoverlapping`, with the same requirement. Every call below
// copies between distinct buffers or within `dst` at a distance >= N (stated at each site).

/// # Safety
/// `s..s+8` readable, `d..d+8` writable, the two ranges disjoint.
#[inline(always)]
unsafe fn memcpy8(d: *mut u8, s: *const u8) {
    // SAFETY: the caller guarantees both 8-byte ranges are in bounds and disjoint.
    unsafe { ptr::copy_nonoverlapping(s, d, 8) }
}

/// # Safety
/// `s..s+16` readable, `d..d+16` writable, the two ranges disjoint.
#[inline(always)]
unsafe fn memcpy16(d: *mut u8, s: *const u8) {
    // SAFETY: the caller guarantees both 16-byte ranges are in bounds and disjoint.
    unsafe { ptr::copy_nonoverlapping(s, d, 16) }
}

/// # Safety
/// `s..s+4` readable, `d..d+4` writable, the two ranges disjoint.
#[inline(always)]
unsafe fn memcpy4(d: *mut u8, s: *const u8) {
    // SAFETY: the caller guarantees both 4-byte ranges are in bounds and disjoint.
    unsafe { ptr::copy_nonoverlapping(s, d, 4) }
}

/// # Safety
/// `s..s+2` readable, `d..d+2` writable, the two ranges disjoint.
#[inline(always)]
unsafe fn memcpy2(d: *mut u8, s: *const u8) {
    // SAFETY: the caller guarantees both 2-byte ranges are in bounds and disjoint.
    unsafe { ptr::copy_nonoverlapping(s, d, 2) }
}

/// C: `LZ4_readLE16`.
/// # Safety
/// `p..p+2` readable.
#[inline(always)]
unsafe fn read_le16(p: *const u8) -> usize {
    // SAFETY: the caller guarantees two readable bytes at `p`.
    u16::from_le_bytes(unsafe { ptr::read_unaligned(p as *const [u8; 2]) }) as usize
}

/// C: `LZ4_wildCopy8` — copies 8 bytes at a time while `d < e`, at least once; can write up
/// to 8 bytes beyond `e`.
/// # Safety
/// With `n = max(8, round_up(e - d, 8))`: `d..d+n` writable, `s..s+n` readable, and
/// `|d - s| >= 8` (each 8-byte chunk's source and destination disjoint).
#[inline(always)]
unsafe fn wild_copy8(dst: *mut u8, src: *const u8, dst_end: *mut u8) {
    let mut d = dst;
    let mut s = src;
    loop {
        // SAFETY: every chunk starts below `max(dst + 8, dst_end)`, covered by the caller's `n`;
        // after the step `d` and `s` are at most `n` past their start, still in (or one past
        // the end of) their buffers, so the in-bounds `add` (C pointer arithmetic) is valid.
        unsafe {
            memcpy8(d, s);
            d = d.add(8);
            s = s.add(8);
        }
        if d >= dst_end {
            break;
        }
    }
}

/// C: `LZ4_wildCopy32` — two 16-byte copies per step while `d < e`, at least once; can write
/// up to 32 bytes beyond `e`.
/// # Safety
/// With `n = max(32, round_up(e - d, 32))`: `d..d+n` writable, `s..s+n` readable, and
/// `|d - s| >= 16` (each 16-byte piece's source and destination disjoint).
#[inline(always)]
unsafe fn wild_copy32(dst: *mut u8, src: *const u8, dst_end: *mut u8) {
    let mut d = dst;
    let mut s = src;
    loop {
        // SAFETY: every step starts below `max(dst + 32, dst_end)`, covered by the caller's `n`;
        // after the step `d` and `s` are at most `n` past their start (in or one past the end
        // of their buffers), so the in-bounds `add` is valid.
        unsafe {
            memcpy16(d, s);
            memcpy16(d.add(16), s.add(16));
            d = d.add(32);
            s = s.add(32);
        }
        if d >= dst_end {
            break;
        }
    }
}

/// C: `LZ4_memcpy_using_offset_base`.
/// # Safety
/// `src + offset == dst`, `offset < 16`, `src >= start of dst buffer`, `dst_end >= dst + 4`,
/// and `dst..dst_end + 8` writable (C: "at least 12 bytes available to write after dstEnd";
/// this function writes at most 8 bytes past `dst_end` since `dst_end >= dst + 4`).
#[inline(always)]
unsafe fn memcpy_using_offset_base(dst: *mut u8, src: *const u8, dst_end: *mut u8, offset: usize) {
    let mut dst_ptr = dst;
    let mut src_ptr = src;
    if offset < 8 {
        // SAFETY: `dst..dst+8` is writable (dst_end >= dst + 4, 8 bytes writable past dst_end).
        // `src` reads: src[0..4] lies in `src..dst+4` (offset >= 0), already in the buffer;
        // `src + inc32table[offset] .. +4` ends at most at `dst + 4` for every offset 0..=7
        // (offset 0: dst..dst+4; 1: dst..dst+4; 2: dst..dst+4; 3: dst-2..dst+2; 4: dst-4..dst;
        // 5: dst-1..dst+3; 6: dst-2..dst+2; 7: dst-3..dst+1), i.e. in bytes just written and
        // disjoint from the destination `dst+4..dst+8`.
        unsafe {
            ptr::write_unaligned(dst_ptr as *mut u32, 0); // C: silence an msan warning when offset==0
            *dst_ptr = *src_ptr;
            *dst_ptr.add(1) = *src_ptr.add(1);
            *dst_ptr.add(2) = *src_ptr.add(2);
            *dst_ptr.add(3) = *src_ptr.add(3);
            src_ptr = src_ptr.wrapping_add(INC32TABLE[offset]);
            memcpy4(dst_ptr.add(4), src_ptr);
        }
        src_ptr = src_ptr.wrapping_offset(-DEC64TABLE[offset]);
        dst_ptr = dst_ptr.wrapping_add(8);
    } else {
        // SAFETY: offset 8..=15: `src..src+8` ends at most at `dst`, inside the buffer and
        // disjoint from `dst..dst+8`, which is writable as above.
        unsafe { memcpy8(dst_ptr, src_ptr) };
        dst_ptr = dst_ptr.wrapping_add(8);
        src_ptr = src_ptr.wrapping_add(8);
    }
    // Here `dst_ptr - src_ptr` is 8, 8, 8, 9, 8, 10, 12, 14 for offset 0..=7 and `offset` for
    // 8..=15, so each 8-byte chunk reads bytes already final, and `src_ptr >= start`.
    // SAFETY: writes end below `dst_end + 8` (writable by the caller's contract); reads trail
    // the writes by at least 8 bytes (each chunk's ranges disjoint) and start at or after the
    // buffer start.
    unsafe { wild_copy8(dst_ptr, src_ptr, dst_end) };
}

/// C: `LZ4_memcpy_using_offset` (presumes `dstEnd >= dstPtr + MINMATCH` and at least 12
/// bytes writable after `dstEnd`).
/// # Safety
/// As `memcpy_using_offset_base`.
#[inline(always)]
unsafe fn memcpy_using_offset(dst: *mut u8, src: *const u8, dst_end: *mut u8, offset: usize) {
    let mut v = [0u8; 8];
    match offset {
        1 => {
            // C: MEM_INIT(v, *srcPtr, 8);
            // SAFETY: `src = dst - 1` is inside the buffer (caller).
            v = [unsafe { *src }; 8];
        }
        2 => {
            // SAFETY: `src..src+2 == dst-2..dst`, inside the buffer (caller).
            unsafe {
                memcpy2(v.as_mut_ptr(), src);
                memcpy2(v.as_mut_ptr().add(2), src);
                memcpy4(v.as_mut_ptr().add(4), v.as_ptr());
            }
        }
        4 => {
            // SAFETY: `src..src+4 == dst-4..dst`, inside the buffer (caller).
            unsafe {
                memcpy4(v.as_mut_ptr(), src);
                memcpy4(v.as_mut_ptr().add(4), src);
            }
        }
        _ => {
            // SAFETY: forwarded caller contract.
            unsafe { memcpy_using_offset_base(dst, src, dst_end, offset) };
            return;
        }
    }
    let mut dst_ptr = dst;
    // SAFETY: `dst..dst+8` writable (dst_end >= dst + 4 and 8 bytes writable past dst_end).
    unsafe {
        memcpy8(dst_ptr, v.as_ptr());
        dst_ptr = dst_ptr.add(8);
    }
    while dst_ptr < dst_end {
        // SAFETY: `dst_ptr < dst_end`, so `dst_ptr + 8 <= dst_end + 7`, writable (caller), and
        // the advanced pointer stays inside the buffer.
        unsafe {
            memcpy8(dst_ptr, v.as_ptr());
            dst_ptr = dst_ptr.add(8);
        }
    }
}

const RVL_ERROR: usize = usize::MAX;

/// C: `read_variable_length`.
/// # Safety
/// If `!initial_check`, `*ip` must be readable. `ilimit < iend` for the input buffer `iend`
/// (both callers pass `iend - 15` or `iend - 4`): each further byte is read only while the
/// previous `*ip <= ilimit`, i.e. the next read is at `<= ilimit < iend`.
#[inline(always)]
unsafe fn read_variable_length(
    ip: &mut *const u8,
    ilimit: *const u8,
    initial_check: bool,
) -> usize {
    let mut length: usize = 0;
    if initial_check && *ip >= ilimit {
        // read limit reached
        return RVL_ERROR;
    }
    // SAFETY: either `initial_check` and `*ip < ilimit < iend`, or the caller guarantees it.
    let mut s = unsafe { **ip } as usize;
    *ip = ip.wrapping_add(1);
    length += s;
    if *ip > ilimit {
        return RVL_ERROR;
    }
    // accumulator overflow detection (32-bit mode only)
    if core::mem::size_of::<usize>() < 8 && length > usize::MAX / 2 {
        return RVL_ERROR;
    }
    if s != 255 {
        return length;
    }
    loop {
        // SAFETY: the previous check left `*ip <= ilimit < iend`.
        s = unsafe { **ip } as usize;
        *ip = ip.wrapping_add(1);
        length = length.wrapping_add(s);
        if *ip > ilimit {
            return RVL_ERROR;
        }
        if core::mem::size_of::<usize>() < 8 && length > usize::MAX / 2 {
            return RVL_ERROR;
        }
        if s != 255 {
            break;
        }
    }
    length
}

/// Where the safe loop is entered from (C: the `goto` targets reached from the fast loop).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    /// The top of the loop: read a token.
    Token,
    /// C: `goto safe_literal_copy` (token and literal length already decoded).
    SafeLiteralCopy,
    /// C: `goto safe_match_copy` (offset, `match` and full match length already decoded).
    SafeMatchCopy,
}

/// Decodes the LZ4 block `src` into `dst`, which must be large enough for the whole block
/// (C: `LZ4_decompress_safe(src, dst, srcSize, dstCapacity)`). Returns the number of bytes
/// written. Bytes of `dst` beyond the returned length, and all of `dst` on error, may have
/// been overwritten.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, DecodeError> {
    let src_size = src.len();
    let output_size = dst.len();

    // C takes `int` sizes; `LZ4_decompress_safe` rejects `outputSize < 0`, and `srcSize`
    // is used as is. Not applicable to `usize` lengths.

    // Limit pointers (`oend - 64`, `iend - 32`, ...) are compared as addresses. They must
    // not wrap below address 0 for the comparisons to mean what they mean in C. Real
    // allocations are never this low (the first page is unmapped on every hosted target);
    // empty slices may be (`NonNull::dangling()` is address 1), but an empty `dst` returns
    // before any limit is formed and an empty `src` is rejected before any is used.
    // This check makes the function sound without relying on that.
    if (output_size != 0 && (dst.as_ptr() as usize) < MAX_END_SUBTRAHEND)
        || (src_size != 0 && (src.as_ptr() as usize) < MAX_END_SUBTRAHEND)
    {
        return Err(DecodeError);
    }

    let mut ip: *const u8 = src.as_ptr();
    let iend: *const u8 = ip.wrapping_add(src_size);

    let dst_start: *mut u8 = dst.as_mut_ptr();
    let mut op: *mut u8 = dst_start;
    let oend: *mut u8 = op.wrapping_add(output_size);
    let mut cpy: *mut u8;

    // Set up the "end" pointers for the shortcut.
    let shortiend: *const u8 = iend.wrapping_sub(14 /*maxLL*/ + 2 /*offset*/);
    let shortoend: *mut u8 = oend.wrapping_sub(14 /*maxLL*/ + 18 /*maxML*/);

    // C leaves these uninitialised; Rust's definite-initialisation analysis cannot see that
    // the `entry` state only reaches a label with them set, so they start at 0 / null.
    let mut match_: *const u8 = ptr::null();
    let mut offset: usize = 0;
    let mut token: usize = 0;
    let mut length: usize = 0;

    // Special cases
    if output_size == 0 {
        // Empty output buffer
        // SAFETY: `src_size == 1`, so `ip` points at one readable byte (short-circuit).
        return if src_size == 1 && unsafe { *ip } == 0 {
            Ok(0)
        } else {
            Err(DecodeError)
        };
    }
    if src_size == 0 {
        return Err(DecodeError);
    }

    // `match >= lowPrefix` and `match + dictSize < lowPrefix` with `lowPrefix == dst`,
    // `dictSize == 0`, written on distances so that `op - offset` is never formed below `dst`.
    // Equivalent to C's pointer comparisons (which assume no wrap below address 0).
    macro_rules! match_in_prefix {
        () => {
            offset <= (op as usize - dst_start as usize)
        };
    }

    let mut entry = Entry::Token;

    // C: if ((oend - op) < FASTLOOP_SAFE_DISTANCE) goto safe_decode;
    // The fast loop below is skipped by the `if`; leaving it with `break 'fast` lands at
    // `safe_decode` with `entry` saying which label inside the safe loop to start at.
    if (oend as usize - op as usize) >= FASTLOOP_SAFE_DISTANCE {
        // Fast loop: decode sequences as long as output < oend - FASTLOOP_SAFE_DISTANCE
        'fast: loop {
            // Invariant: oend - op >= FASTLOOP_SAFE_DISTANCE and ip < iend.
            // SAFETY: ip < iend (on entry src_size != 0; every path back to here leaves
            // ip <= iend - 1, see the reads of the offset and match length below).
            token = unsafe { *ip } as usize;
            ip = ip.wrapping_add(1);
            length = token >> ML_BITS; // literal length

            // decode literal length
            if length == RUN_MASK {
                // SAFETY: initial_check is on; ilimit = iend - 15 < iend.
                let addl =
                    unsafe { read_variable_length(&mut ip, iend.wrapping_sub(RUN_MASK), true) };
                if addl == RVL_ERROR {
                    return Err(DecodeError);
                }
                length = length.wrapping_add(addl);
                if (op as usize).wrapping_add(length) < op as usize {
                    return Err(DecodeError); // overflow detection
                }
                if (ip as usize).wrapping_add(length) < ip as usize {
                    return Err(DecodeError); // overflow detection
                }

                // copy literals
                if op.wrapping_add(length) > oend.wrapping_sub(32)
                    || ip.wrapping_add(length) > iend.wrapping_sub(32)
                {
                    entry = Entry::SafeLiteralCopy; // C: goto safe_literal_copy;
                    break 'fast;
                }
                // SAFETY: op + length <= oend - 32 and ip + length <= iend - 32, so the
                // rounded-up 32-byte steps (at most length + 31 bytes) stay inside both.
                unsafe { wild_copy32(op, ip, op.add(length)) };
                // SAFETY: both stay inside their buffers per the check above.
                unsafe {
                    ip = ip.add(length);
                    op = op.add(length);
                }
            } else if ip <= iend.wrapping_sub(16 + 1 /*max lit + offset + nextToken*/) {
                // We don't need to check oend, since we check it once for each loop below.
                // Literals can only be <= 14, but copy 16 bytes (a register).
                // SAFETY: ip + 16 <= iend - 1; oend - op >= 64 (loop invariant).
                unsafe {
                    memcpy16(op, ip);
                    ip = ip.add(length);
                    op = op.add(length);
                }
            } else {
                entry = Entry::SafeLiteralCopy; // C: goto safe_literal_copy;
                break 'fast;
            }

            // get offset
            // SAFETY: after the 16-byte path ip <= (iend - 17) + 14, so ip + 2 <= iend - 1;
            // after the wildCopy32 path ip <= iend - 32.
            offset = unsafe { read_le16(ip) };
            ip = ip.wrapping_add(2);
            match_ = op.wrapping_sub(offset);

            // get matchlength
            length = token & ML_MASK;

            if length == ML_MASK {
                // SAFETY: *ip is readable (ip <= iend - 1 as above); ilimit = iend - 4 < iend.
                let addl = unsafe {
                    read_variable_length(&mut ip, iend.wrapping_sub(LASTLITERALS - 1), false)
                };
                if addl == RVL_ERROR {
                    return Err(DecodeError);
                }
                length = length.wrapping_add(addl);
                length = length.wrapping_add(MINMATCH);
                if (op as usize).wrapping_add(length) < op as usize {
                    return Err(DecodeError); // overflow detection
                }
                if op.wrapping_add(length) >= oend.wrapping_sub(FASTLOOP_SAFE_DISTANCE) {
                    entry = Entry::SafeMatchCopy; // C: goto safe_match_copy;
                    break 'fast;
                }
            } else {
                length += MINMATCH;
                if op.wrapping_add(length) >= oend.wrapping_sub(FASTLOOP_SAFE_DISTANCE) {
                    entry = Entry::SafeMatchCopy; // C: goto safe_match_copy;
                    break 'fast;
                }

                // Fastpath check: skip LZ4_wildCopy32 when true
                // C: if ((dict == withPrefix64k) || (match >= lowPrefix))
                if match_in_prefix!() && offset >= 8 {
                    // SAFETY: dst <= match <= op - 8; op + length < oend - 64, so op + 18 and
                    // match + 18 <= op + 10 are inside dst. offset >= 8 keeps each 8/8/2
                    // piece's source and destination disjoint.
                    unsafe {
                        memcpy8(op, match_);
                        memcpy8(op.add(8), match_.add(8));
                        memcpy2(op.add(16), match_.add(16));
                        op = op.add(length);
                    }
                    continue 'fast;
                }
            }

            // C: if (checkOffset && (unlikely(match + dictSize < lowPrefix))) goto _output_error;
            if !match_in_prefix!() {
                return Err(DecodeError);
            }
            // (dict == usingExtDict) branch: not compiled for noDict.

            // copy match within block
            cpy = op.wrapping_add(length);

            if offset < 16 {
                // SAFETY: match = op - offset >= dst (checked above), cpy = op + length with
                // length >= 4 and cpy < oend - 64, so cpy + 12 is writable.
                unsafe { memcpy_using_offset(op, match_, cpy, offset) };
            } else {
                // SAFETY: writes end below cpy + 32 < oend; reads end below match + length
                // + 32 < oend; match >= dst; offset >= 16 keeps each 16-byte piece's ranges disjoint.
                unsafe { wild_copy32(op, match_, cpy) };
            }

            op = cpy; // wildcopy correction
        }
    }

    // safe_decode:
    // Main Loop: decode remaining sequences where output < FASTLOOP_SAFE_DISTANCE.
    // The labelled blocks end at C's labels: after 'lit is `safe_literal_copy`, after 'cm is
    // `_copy_match`, after 'smc is `safe_match_copy`.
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
                    // SAFETY: ip < iend: src_size != 0 on the first pass; after a match ip
                    // <= iend - 4 (read_variable_length limit) or <= iend - 6 (literal
                    // check below); after the shortcut ip < shortiend + 16 = iend.
                    token = unsafe { *ip } as usize;
                    ip = ip.wrapping_add(1);
                    length = token >> ML_BITS; // literal length

                    // A two-stage shortcut for the most common case (see C).
                    if length != RUN_MASK && (ip < shortiend) & (op <= shortoend) {
                        // Copy the literals
                        // SAFETY: ip + 16 < iend; op + 16 <= oend - 16.
                        unsafe {
                            memcpy16(op, ip);
                            op = op.add(length);
                            ip = ip.add(length);
                        }

                        // The second stage: prepare for match copying, decode full info.
                        length = token & ML_MASK; // match length
                        // SAFETY: ip < shortiend + 14 = iend - 2.
                        offset = unsafe { read_le16(ip) };
                        ip = ip.wrapping_add(2);
                        match_ = op.wrapping_sub(offset);

                        // Do not deal with overlapping matches.
                        if length != ML_MASK && offset >= 8 && match_in_prefix!() {
                            // Copy the match.
                            // SAFETY: op <= shortoend + 14 = oend - 18; dst <= match <= op - 8.
                            unsafe {
                                memcpy8(op, match_);
                                memcpy8(op.add(8), match_.add(8));
                                memcpy2(op.add(16), match_.add(16));
                                op = op.add(length + MINMATCH);
                            }
                            // Both stages worked, load the next token.
                            continue 'safe;
                        }

                        // The second stage didn't work out, but the info is ready.
                        // Propel it right to the point of match copying.
                        break 'cm; // C: goto _copy_match;
                    }

                    // decode literal length
                    if length == RUN_MASK {
                        // SAFETY: initial_check is on; ilimit = iend - 15 < iend.
                        let addl = unsafe {
                            read_variable_length(&mut ip, iend.wrapping_sub(RUN_MASK), true)
                        };
                        if addl == RVL_ERROR {
                            return Err(DecodeError);
                        }
                        length = length.wrapping_add(addl);
                        if (op as usize).wrapping_add(length) < op as usize {
                            return Err(DecodeError); // overflow detection
                        }
                        if (ip as usize).wrapping_add(length) < ip as usize {
                            return Err(DecodeError); // overflow detection
                        }
                    }
                }
                // safe_literal_copy:
                // copy literals
                cpy = op.wrapping_add(length);

                if cpy > oend.wrapping_sub(MFLIMIT)
                    || ip.wrapping_add(length) > iend.wrapping_sub(2 + 1 + LASTLITERALS)
                {
                    // We must be on the last sequence (or invalid) because of the parsing
                    // limitations, so check that we exactly consume the input and don't
                    // overrun the output buffer.
                    if ip.wrapping_add(length) != iend || cpy > oend {
                        return Err(DecodeError);
                    }
                    // SAFETY: ip + length == iend and op + length <= oend. src and dst are
                    // distinct borrows; `ptr::copy` is C's LZ4_memmove.
                    unsafe {
                        ptr::copy(ip, op, length);
                        ip = ip.add(length);
                        op = op.add(length);
                    }
                    let _ = ip;
                    // Necessarily EOF when !partialDecoding.
                    break 'safe;
                } else {
                    // SAFETY: cpy <= oend - 12 so writes end at or below cpy + 7 < oend;
                    // ip + length <= iend - 8 so reads end at or below ip + length + 7 < iend.
                    unsafe {
                        wild_copy8(op, ip, cpy); // can overwrite up to 8 bytes beyond cpy
                        ip = ip.add(length);
                    }
                    op = cpy;
                }

                // get offset
                // SAFETY: ip <= iend - 8.
                offset = unsafe { read_le16(ip) };
                ip = ip.wrapping_add(2);
                match_ = op.wrapping_sub(offset);

                // get matchlength
                length = token & ML_MASK;
            }
            // _copy_match:
            if length == ML_MASK {
                // SAFETY: *ip readable: ip <= iend - 6 (literal path) or ip < iend (shortcut,
                // ip < shortiend + 16); ilimit = iend - 4 < iend.
                let addl = unsafe {
                    read_variable_length(&mut ip, iend.wrapping_sub(LASTLITERALS - 1), false)
                };
                if addl == RVL_ERROR {
                    return Err(DecodeError);
                }
                length = length.wrapping_add(addl);
                if (op as usize).wrapping_add(length) < op as usize {
                    return Err(DecodeError); // overflow detection
                }
            }
            length = length.wrapping_add(MINMATCH);
        }
        // safe_match_copy:
        // C: if ((checkOffset) && (unlikely(match + dictSize < lowPrefix))) goto _output_error;
        if !match_in_prefix!() {
            return Err(DecodeError);
        }
        // (dict == usingExtDict) branch: not compiled for noDict.

        // copy match within block
        cpy = op.wrapping_add(length);

        // partialDecoding branch: not compiled for decode_full_block.

        // Every way here leaves op <= oend - 12: from the literal path cpy <= oend - 12; from
        // the shortcut op <= shortoend + 14 = oend - 18; from the fast loop op <= oend - 50
        // (16-byte literal path) or op <= oend - 32 (wildCopy32 literal path).
        if offset < 8 {
            // SAFETY: op..op+8 <= oend - 4 is writable; match >= dst (checked above) and the
            // reads end at most at op + 4 (see memcpy_using_offset_base), so the memcpy4
            // source is disjoint from its destination op+4..op+8.
            unsafe {
                ptr::write_unaligned(op as *mut u32, 0); // silence msan warning when offset==0
                *op = *match_;
                *op.add(1) = *match_.add(1);
                *op.add(2) = *match_.add(2);
                *op.add(3) = *match_.add(3);
                match_ = match_.wrapping_add(INC32TABLE[offset]);
                memcpy4(op.add(4), match_);
            }
            match_ = match_.wrapping_offset(-DEC64TABLE[offset]);
        } else {
            // SAFETY: op + 8 <= oend - 4; match..match+8 ends at or before op (offset >= 8).
            unsafe { memcpy8(op, match_) };
            match_ = match_.wrapping_add(8);
        }
        op = op.wrapping_add(8);

        if cpy > oend.wrapping_sub(MATCH_SAFEGUARD_DISTANCE) {
            let o_copy_limit = oend.wrapping_sub(WILDCOPYLENGTH - 1);
            if cpy > oend.wrapping_sub(LASTLITERALS) {
                // Error: last LASTLITERALS bytes must be literals (uncompressed)
                return Err(DecodeError);
            }
            if op < o_copy_limit {
                // SAFETY: chunks start below oend - 7, so writes end at or below oend; reads
                // trail writes by >= 8 bytes (op - match is 8..=14 or offset >= 8), so each
                // chunk's ranges are disjoint, and start at or after dst.
                unsafe { wild_copy8(op, match_, o_copy_limit) };
                match_ = match_.wrapping_add(o_copy_limit as usize - op as usize);
                op = o_copy_limit;
            }
            while op < cpy {
                // SAFETY: op < cpy <= oend - 5; match < op.
                unsafe {
                    *op = *match_;
                    op = op.add(1);
                    match_ = match_.add(1);
                }
            }
        } else {
            // SAFETY: cpy <= oend - 12 and cpy >= (op - 8) + 4, so op + 8 <= oend; when
            // length > 16 the wildCopy8 writes end at or below cpy + 7 < oend. Reads trail
            // the writes by >= 8 bytes (disjoint chunks) and start at or after dst.
            unsafe {
                memcpy8(op, match_);
                if length > 16 {
                    wild_copy8(op.add(8), match_.add(8), cpy);
                }
            }
        }
        op = cpy; // wildcopy correction
    }

    // end of decoding
    Ok(op as usize - dst_start as usize)
}
