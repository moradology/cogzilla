//! LSB-first bitstream writer and `U32`/TOC field helpers.

pub(super) struct LsbBitWriter {
    pub(super) buf: Vec<u8>,
    pub(super) acc: u64,
    pub(super) bits: u32,
}

impl LsbBitWriter {
    #[inline]
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    pub(super) fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        debug_assert!(n <= 32);
        let masked = if n == 32 {
            u64::from(val)
        } else {
            u64::from(val) & ((1u64 << n) - 1)
        };
        self.acc |= masked << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.buf.push(self.acc as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    pub(super) fn write_bool(&mut self, b: bool) {
        self.write_bits(u32::from(b), 1);
    }

    #[inline]
    pub(super) fn zero_pad_to_byte(&mut self) {
        if self.bits > 0 {
            self.buf.push(self.acc as u8);
            self.acc = 0;
            self.bits = 0;
        }
    }

    #[inline]
    pub(super) fn append_aligned_bytes(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.bits, 0);
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub(super) fn write_u32(&mut self, val: u32, specs: [(u32, u32); 4]) {
        for (sel, &(offset, nbits)) in specs.iter().enumerate() {
            if nbits == 0 {
                if val == offset {
                    self.write_bits(sel as u32, 2);
                    return;
                }
            } else if val >= offset {
                let delta = val - offset;
                if nbits == 32 || delta < (1u32 << nbits) {
                    self.write_bits(sel as u32, 2);
                    self.write_bits(delta, nbits);
                    return;
                }
            }
        }
        // Unreachable for valid spec ranges; saturate to selector 3.
        let (offset, nbits) = specs[3];
        self.write_bits(3, 2);
        self.write_bits(val.saturating_sub(offset), nbits);
    }

    #[inline]
    pub(super) fn write_u64_zero(&mut self) {
        self.write_bits(0, 2);
    }

    #[inline]
    pub(super) fn write_enum(&mut self, val: u32) {
        self.write_u32(val, [(0, 0), (1, 0), (2, 4), (18, 6)]);
    }

    #[inline]
    pub(super) fn finish(mut self) -> Vec<u8> {
        self.zero_pad_to_byte();
        self.buf
    }
}

#[inline]
pub(super) fn write_toc_size(bw: &mut LsbBitWriter, size: u32) {
    bw.write_u32(size, [(0, 10), (1024, 14), (17408, 22), (4_211_712, 30)]);
}

#[inline]
pub(super) const fn pack_signed(v: i32) -> u32 {
    ((v as u32) << 1) ^ ((v >> 31) as u32)
}

#[inline]
pub(super) const fn add_log2_ceil(x: u32) -> u32 {
    if x >= 0x8000_0000 {
        32
    } else {
        (x + 1).next_power_of_two().trailing_zeros()
    }
}
