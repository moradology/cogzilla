//! Stable byte hashes used in cache keys and fingerprints.

/// Initial state for a 64-bit FNV-1a hash.
pub const FNV1A64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Continue a 64-bit FNV-1a hash with the next bytes in the stream.
#[inline]
pub fn fnv1a64_update(mut state: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        state = (state ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    state
}

/// Compute the 64-bit FNV-1a hash of a byte slice.
#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_update(FNV1A64_OFFSET_BASIS, bytes)
}
