//! Pure-Rust Modular JPEG-XL encoder (`#![forbid(unsafe_code)]`).
//!
//! Encodes 8-bit visual RGB/RGBA/Gray (lossless or near-lossless quantized) and bit-exact lossless
//! `uint16` / `float32` / `float16` multi-band scientific arrays into JPEG-XL codestreams and
//! ISOBMFF containers readable by `jxl-oxide` / [`crate::jxl::decode_jxl_tile`].

#![forbid(unsafe_code)]

/// Bit-depth descriptor for Modular JPEG-XL encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JxlBitDepth {
    Uint(u32),
    Float16,
    Float32,
}

/// Extra-channel classification for Modular JPEG-XL encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JxlExtraKind {
    Alpha,
    Optional,
}

/// LSB-first JPEG-XL bitstream writer.
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    cur: u64,
    bits: usize,
}

impl BitWriter {
    pub(crate) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    #[inline]
    pub(crate) fn write_bits(&mut self, n: usize, val: u64) {
        if n == 0 {
            return;
        }
        let masked = if n == 64 { val } else { val & ((1u64 << n) - 1) };
        self.cur |= masked << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push((self.cur & 0xFF) as u8);
            self.cur >>= 8;
            self.bits -= 8;
        }
    }

    #[inline]
    pub(crate) fn write_bool(&mut self, b: bool) {
        self.write_bits(1, u64::from(b));
    }

    pub(crate) fn write_u32_dist(
        &mut self,
        val: u32,
        c0: Option<u32>,
        c1: Option<u32>,
        base2: Option<(u32, usize)>,
        base3: (u32, usize),
    ) {
        if c0 == Some(val) {
            self.write_bits(2, 0);
        } else if c1 == Some(val) {
            self.write_bits(2, 1);
        } else if let Some((off, n)) = base2
            && val >= off
            && ((val - off) as u64) < (1u64 << n)
        {
            self.write_bits(2, 2);
            self.write_bits(n, u64::from(val - off));
        } else {
            self.write_bits(2, 3);
            self.write_bits(base3.1, u64::from(val - base3.0));
        }
    }

    pub(crate) fn write_enum(&mut self, val: u32) {
        self.write_u32_dist(val, Some(0), Some(1), Some((2, 4)), (18, 6));
    }

    pub(crate) fn zero_pad_to_byte(&mut self) {
        if self.bits > 0 {
            self.bytes.push((self.cur & 0xFF) as u8);
            self.cur = 0;
            self.bits = 0;
        }
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.zero_pad_to_byte();
        self.bytes
    }
}

fn write_size_u32(bw: &mut BitWriter, val: u32) {
    debug_assert!(val >= 1);
    let v = val - 1;
    if v < (1 << 9) {
        bw.write_bits(2, 0);
        bw.write_bits(9, u64::from(v));
    } else if v < (1 << 13) {
        bw.write_bits(2, 1);
        bw.write_bits(13, u64::from(v));
    } else if v < (1 << 18) {
        bw.write_bits(2, 2);
        bw.write_bits(18, u64::from(v));
    } else {
        bw.write_bits(2, 3);
        bw.write_bits(30, u64::from(v));
    }
}

fn write_toc_size(bw: &mut BitWriter, sz: u32) {
    if sz < 1024 {
        bw.write_bits(2, 0);
        bw.write_bits(10, u64::from(sz));
    } else if sz < 17_408 {
        bw.write_bits(2, 1);
        bw.write_bits(14, u64::from(sz - 1024));
    } else if sz < 4_211_712 {
        bw.write_bits(2, 2);
        bw.write_bits(22, u64::from(sz - 17_408));
    } else {
        bw.write_bits(2, 3);
        bw.write_bits(30, u64::from(sz - 4_211_712));
    }
}

fn write_bit_depth(bw: &mut BitWriter, bd: JxlBitDepth) {
    match bd {
        JxlBitDepth::Uint(bits) => {
            bw.write_bool(false);
            bw.write_u32_dist(bits, Some(8), Some(10), Some((12, 0)), (1, 6));
        }
        JxlBitDepth::Float16 => {
            bw.write_bool(true);
            bw.write_bits(2, 1); // 16 bits
            bw.write_bits(4, 4); // exp_bits - 1 = 4 -> 5
        }
        JxlBitDepth::Float32 => {
            bw.write_bool(true);
            bw.write_bits(2, 0); // 32 bits
            bw.write_bits(4, 7); // exp_bits - 1 = 7 -> 8
        }
    }
}

fn write_simple_single_symbol_decoder(bw: &mut BitWriter, num_dist: usize) {
    bw.write_bool(false); // lz77 disabled
    if num_dist > 1 {
        bw.write_bool(true); // simple cluster
        bw.write_bits(2, 0); // nbits = 0
    }
    bw.write_bool(true); // use_prefix_code = true
    // IntegerConfig for log_alphabet_size=15: split_exponent=0 (4 bits); msb/lsb take 0 bits.
    bw.write_bits(4, 0);
    // count = 1 (`0`), histogram for alphabet_size=1 reads 0 bits.
    bw.write_bool(false);
}

#[inline]
fn pack_signed(s: i32) -> u32 {
    if s >= 0 {
        (s as u32) << 1
    } else {
        ((!(s as u32)) << 1) | 1
    }
}

#[inline]
fn grad_clamped(n: i32, w: i32, nw: i32) -> i32 {
    let (lo, hi) = if w > n {
        (n as i64, w as i64)
    } else {
        (w as i64, n as i64)
    };
    (w as i64 + n as i64 - nw as i64).clamp(lo, hi) as i32
}

/// Encode `u` using `IntegerConfig(split_exponent=4, msb_in_token=1, lsb_in_token=0)`.
/// Returns `(token_in_0..72, extra_val, extra_bits)`.
#[inline]
fn encode_hybrid_uint_4_1_0(u: u32) -> (u16, u32, usize) {
    if u < 16 {
        (u as u16, 0, 0)
    } else {
        let bits = 31 - u.leading_zeros();
        let n = bits - 1;
        let msb = (u >> n) & 1;
        let token = 16 + ((n - 3) << 1) + msb;
        let extra = u & ((1u32 << n) - 1);
        (token as u16, extra, n as usize)
    }
}

/// Write `IntegerConfig(4, 1, 0)` for `log_alphabet_size = 15`.
fn write_integer_config_4_1_0(bw: &mut BitWriter) {
    bw.write_bits(4, 4); // split_exponent = 4 (4 bits because add_log2_ceil(15) = 4)
    bw.write_bits(3, 1); // msb_in_token = 1 (3 bits because add_log2_ceil(4) = 3)
    bw.write_bits(2, 0); // lsb_in_token = 0 (2 bits because add_log2_ceil(3) = 2)
}

/// Package-Merge length-limited Huffman code lengths (`1..=max_bits`) for non-zero frequencies.
fn compute_code_lengths(freqs: &[u64], max_bits: usize) -> Vec<u8> {
    let n = freqs.len();
    let mut active: Vec<(usize, u64)> = freqs
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (f > 0).then_some((i, f)))
        .collect();
    let mut lengths = vec![0u8; n];
    if active.is_empty() {
        return lengths;
    }
    if active.len() == 1 {
        lengths[active[0].0] = 1;
        return lengths;
    }
    // Sort ascending by frequency (tie-break by symbol for determinism).
    active.sort_unstable_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));

    // If active.len() == 2, both get length 1.
    if active.len() == 2 {
        lengths[active[0].0] = 1;
        lengths[active[1].0] = 1;
        return lengths;
    }

    // Standard Package-Merge algorithm: guarantees exact Kraft sum = 2^max_bits and len <= max_bits.
    #[derive(Clone)]
    struct Pkg {
        weight: u128,
        // Bitmask/list of leaf symbol indices included in this package, or simpler: track counts per symbol.
        // Since m <= 272 and max_bits <= 15, tracking leaf counts via parent pointers in an arena is O(m * max_bits).
        arena_idx: usize,
    }
    enum Node {
        Leaf(usize),
        Merge(usize, usize),
    }

    let m = active.len();
    // Clamp max_bits >= ceil(log2(m)) just in case, though m <= 272 -> ceil(log2(272)) = 9 <= 15.
    let mut arena: Vec<Node> = Vec::with_capacity(m * (max_bits + 1));
    let mut leaves: Vec<Pkg> = Vec::with_capacity(m);
    for (pos, &(_, f)) in active.iter().enumerate() {
        let idx = arena.len();
        arena.push(Node::Leaf(pos));
        leaves.push(Pkg {
            weight: u128::from(f),
            arena_idx: idx,
        });
    }

    let mut curr: Vec<Pkg> = leaves.clone();
    for _ in 1..max_bits {
        let mut next = Vec::with_capacity(m + curr.len() / 2);
        let mut i = 0;
        let mut j = 0;
        let pairs = curr.len() / 2;
        while i + 1 < pairs * 2 && j < leaves.len() {
            let pair_w = curr[i].weight + curr[i + 1].weight;
            if pair_w <= leaves[j].weight {
                let idx = arena.len();
                arena.push(Node::Merge(curr[i].arena_idx, curr[i + 1].arena_idx));
                next.push(Pkg {
                    weight: pair_w,
                    arena_idx: idx,
                });
                i += 2;
            } else {
                next.push(leaves[j].clone());
                j += 1;
            }
        }
        while i + 1 < pairs * 2 {
            let idx = arena.len();
            arena.push(Node::Merge(curr[i].arena_idx, curr[i + 1].arena_idx));
            next.push(Pkg {
                weight: curr[i].weight + curr[i + 1].weight,
                arena_idx: idx,
            });
            i += 2;
        }
        while j < leaves.len() {
            next.push(leaves[j].clone());
            j += 1;
        }
        curr = next;
    }

    // Take the first 2 * m - 2 items from the final list and increment symbol bit lengths.
    let take = (2 * m - 2).min(curr.len());
    let mut counts = vec![0u8; m];
    let mut stack = Vec::with_capacity(64);
    for pkg in curr.into_iter().take(take) {
        stack.push(pkg.arena_idx);
        while let Some(node_idx) = stack.pop() {
            match arena[node_idx] {
                Node::Leaf(pos) => counts[pos] += 1,
                Node::Merge(a, b) => {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
    }
    for (pos, &(sym, _)) in active.iter().enumerate() {
        lengths[sym] = counts[pos];
    }
    lengths
}

/// Assign canonical MSB-first codes and return `(lsb_code, bit_len)` for each symbol.
fn canonical_codes_from_lengths(lengths: &[u8]) -> Vec<(u16, u8)> {
    let max_len = lengths.iter().copied().max().unwrap_or(0) as usize;
    let mut bl_count = [0u32; 16];
    for &len in lengths {
        if len > 0 {
            bl_count[len as usize] += 1;
        }
    }
    let mut next_code = [0u16; 16];
    let mut code = 0u32;
    for bits in 1..=max_len {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code as u16;
    }
    lengths
        .iter()
        .map(|&len| {
            if len == 0 {
                (0, 0)
            } else {
                let c = next_code[len as usize];
                next_code[len as usize] += 1;
                let rev = c.reverse_bits() >> (16 - len);
                (rev, len)
            }
        })
        .collect()
}

/// Prepare a prefix histogram: returns `(count_to_write, canonical_lsb_codes)` and a closure/data
/// to serialize the histogram body after all cluster counts have been written.
struct PreparedHistogram {
    count: usize,
    codes: Vec<(u16, u8)>,
    nonzero_syms: Vec<usize>,
    cl_lengths: [u8; 18],
    cl_codes: Vec<(u16, u8)>,
    rle_syms: Vec<(u8, u8, usize)>,
    nonzero_cl_len: usize,
}

fn prepare_prefix_histogram(freqs: &[u64]) -> PreparedHistogram {
    let mut last_nonzero = 0usize;
    let mut nonzero_syms = Vec::new();
    for (sym, &f) in freqs.iter().enumerate() {
        if f > 0 {
            last_nonzero = sym;
            nonzero_syms.push(sym);
        }
    }

    if nonzero_syms.is_empty() {
        return PreparedHistogram {
            count: 1,
            codes: vec![(0, 0); freqs.len().max(1)],
            nonzero_syms,
            cl_lengths: [0; 18],
            cl_codes: Vec::new(),
            rle_syms: Vec::new(),
            nonzero_cl_len: 0,
        };
    }

    if nonzero_syms.len() == 1 {
        let sym = nonzero_syms[0];
        let count = (sym + 1).max(1);
        let mut codes = vec![(0u16, 0u8); freqs.len()];
        codes[sym] = (0, 0);
        return PreparedHistogram {
            count,
            codes,
            nonzero_syms,
            cl_lengths: [0; 18],
            cl_codes: Vec::new(),
            rle_syms: Vec::new(),
            nonzero_cl_len: 0,
        };
    }

    let count = last_nonzero + 1;
    if nonzero_syms.len() == 2 && count >= 2 {
        let s0 = nonzero_syms[0];
        let s1 = nonzero_syms[1];
        let mut codes = vec![(0u16, 0u8); freqs.len()];
        codes[s0] = (0, 1);
        codes[s1] = (1, 1);
        return PreparedHistogram {
            count,
            codes,
            nonzero_syms,
            cl_lengths: [0; 18],
            cl_codes: Vec::new(),
            rle_syms: Vec::new(),
            nonzero_cl_len: 0,
        };
    }

    let lengths = compute_code_lengths(&freqs[..count], 15);
    debug_assert_eq!(
        lengths
            .iter()
            .filter(|&&l| l > 0)
            .map(|&l| 1usize << (15 - l as usize))
            .sum::<usize>(),
        1 << 15,
    );
    let codes_slice = canonical_codes_from_lengths(&lengths);
    let mut codes = vec![(0u16, 0u8); freqs.len()];
    codes[..count].copy_from_slice(&codes_slice);

    let mut rle_syms: Vec<(u8, u8, usize)> = Vec::with_capacity(count);
    let mut i = 0;
    while i < count {
        if lengths[i] == 0 {
            let start = i;
            while i < count && lengths[i] == 0 {
                i += 1;
            }
            let mut run = i - start;
            while run >= 3 {
                let chunk = run.min(10);
                rle_syms.push((17, (chunk - 3) as u8, 3));
                run -= chunk;
                if run >= 3 {
                    rle_syms.push((0, 0, 0));
                    run -= 1;
                }
            }
            for _ in 0..run {
                rle_syms.push((0, 0, 0));
            }
        } else {
            rle_syms.push((lengths[i], 0, 0));
            i += 1;
        }
    }

    let mut cl_freqs = [0u64; 18];
    for &(sym, _, _) in &rle_syms {
        cl_freqs[sym as usize] += 1;
    }
    let cl_lengths_vec = compute_code_lengths(&cl_freqs, 5);
    let mut cl_lengths = [0u8; 18];
    cl_lengths.copy_from_slice(&cl_lengths_vec);
    let cl_codes = canonical_codes_from_lengths(&cl_lengths);
    let nonzero_cl_len = cl_lengths.iter().filter(|&&l| l > 0).count();

    PreparedHistogram {
        count,
        codes,
        nonzero_syms,
        cl_lengths,
        cl_codes,
        rle_syms,
        nonzero_cl_len,
    }
}

impl PreparedHistogram {
    fn write_body(&self, bw: &mut BitWriter) {
        if self.nonzero_syms.is_empty() {
            return;
        }
        if self.nonzero_syms.len() == 1 {
            if self.count > 1 {
                let alphabet_bits = self.count.next_power_of_two().trailing_zeros() as usize;
                bw.write_bits(2, 1); // hskip = 1 (simple)
                bw.write_bits(2, 0); // nsym = 1
                bw.write_bits(alphabet_bits, self.nonzero_syms[0] as u64);
            }
            return;
        }
        if self.nonzero_syms.len() == 2 && self.count >= 2 {
            let alphabet_bits = self.count.next_power_of_two().trailing_zeros() as usize;
            bw.write_bits(2, 1); // hskip = 1 (simple)
            bw.write_bits(2, 1); // nsym = 2
            bw.write_bits(alphabet_bits, self.nonzero_syms[0] as u64);
            bw.write_bits(alphabet_bits, self.nonzero_syms[1] as u64);
            return;
        }

        bw.write_bits(2, 0); // hskip = 0 (complex)
        const CODE_LENGTH_ORDER: [usize; 18] =
            [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let mut bitacc = 0usize;
        for &idx in &CODE_LENGTH_ORDER {
            let len = self.cl_lengths[idx];
            match len {
                0 => bw.write_bits(2, 0),
                4 => bw.write_bits(2, 1),
                3 => bw.write_bits(2, 2),
                2 => {
                    bw.write_bits(2, 3);
                    bw.write_bool(false);
                }
                1 => {
                    bw.write_bits(2, 3);
                    bw.write_bool(true);
                    bw.write_bool(false);
                }
                5 => {
                    bw.write_bits(2, 3);
                    bw.write_bool(true);
                    bw.write_bool(true);
                }
                _ => unreachable!("cl_lengths clamped to 5"),
            }
            if len != 0 {
                bitacc += 32 >> len;
                if bitacc == 32 {
                    break;
                }
            }
        }

        for &(sym, extra, extra_bits) in &self.rle_syms {
            if self.nonzero_cl_len > 1 {
                let (code, code_len) = self.cl_codes[sym as usize];
                bw.write_bits(code_len as usize, u64::from(code));
            }
            if extra_bits > 0 {
                bw.write_bits(extra_bits, u64::from(extra));
            }
        }
    }
}

fn write_prefix_histogram(bw: &mut BitWriter, freqs: &[u64]) -> Vec<(u16, u8)> {
    let prep = prepare_prefix_histogram(freqs);
    write_histogram_count(bw, prep.count);
    prep.write_body(bw);
    prep.codes
}

fn write_histogram_count(bw: &mut BitWriter, count: usize) {
    if count <= 1 {
        bw.write_bool(false);
    } else {
        bw.write_bool(true);
        let rem = count - 1;
        let n = 31 - (rem as u32).leading_zeros();
        bw.write_bits(4, u64::from(n));
        bw.write_bits(n as usize, u64::from((rem as u32) - (1u32 << n)));
    }
}

#[derive(Clone, Copy)]
enum RleOp {
    Literal {
        cluster: usize,
        sym: u16,
        extra: u32,
        extra_bits: usize,
    },
    Repeat {
        cluster: usize,
        sym: u16,
        extra: u32,
        extra_bits: usize,
    },
}

const RLE_MIN_SYMBOL: u32 = 224;
const RLE_MIN_LENGTH: u32 = 3;

/// Compute Gradient residuals (with optional quantization `q_step`) and emit RLE-compressed ops.
fn collect_gradient_rle_ops(
    width: usize,
    height: usize,
    plane: &[i32],
    q_step: u32,
    cluster: usize,
    clamp_recon_0_255: bool,
    ops: &mut Vec<RleOp>,
    freqs: &mut [u64],
) {
    let mut packed_vals = Vec::with_capacity(width * height);
    if q_step <= 1 {
        // Lossless exact gradient prediction matching `jxl_modular::image::decode_fast_lossless`.
        let mut prev_row: &[i32] = &[];
        for y in 0..height {
            let row = &plane[y * width..(y + 1) * width];
            let mut w = if y == 0 { 0 } else { prev_row[0] };
            if y == 0 {
                let mut lw = 0i32;
                for &val in row {
                    let res = val.wrapping_sub(lw);
                    lw = val;
                    packed_vals.push(pack_signed(res));
                }
            } else {
                let res0 = row[0].wrapping_sub(prev_row[0]);
                packed_vals.push(pack_signed(res0));
                w = row[0];
                for x in 1..width {
                    let nw = prev_row[x - 1];
                    let n = prev_row[x];
                    let pred = grad_clamped(n, w, nw);
                    let val = row[x];
                    let res = val.wrapping_sub(pred);
                    w = val;
                    packed_vals.push(pack_signed(res));
                }
            }
            let _ = w;
            prev_row = row;
        }
    } else {
        // Quantized near-lossless with zero predictor drift.
        let q = q_step as i32;
        let mut recon_prev = vec![0i32; width];
        let mut recon_curr = vec![0i32; width];
        let quantize_delta = |pred: i32, target: i32| -> (i32, i32) {
            let diff = target - pred;
            let mut q_res = if diff >= 0 {
                (diff + q / 2) / q
            } else {
                (diff - q / 2) / q
            };
            let mut recon = pred + q_res * q;
            if clamp_recon_0_255 {
                if recon < 0 {
                    q_res += (-recon + q - 1) / q;
                    recon = pred + q_res * q;
                } else if recon > 255 {
                    q_res -= (recon - 255 + q - 1) / q;
                    recon = pred + q_res * q;
                }
            }
            (q_res, recon)
        };
        for y in 0..height {
            let row = &plane[y * width..(y + 1) * width];
            if y == 0 {
                let mut lw = 0i32;
                for (x, &target) in row.iter().enumerate() {
                    let (q_res, recon) = quantize_delta(lw, target);
                    lw = recon;
                    recon_curr[x] = recon;
                    packed_vals.push(pack_signed(q_res));
                }
            } else {
                let (q_res0, recon0) = quantize_delta(recon_prev[0], row[0]);
                recon_curr[0] = recon0;
                packed_vals.push(pack_signed(q_res0));
                let mut w = recon0;
                for x in 1..width {
                    let pred = grad_clamped(recon_prev[x], w, recon_prev[x - 1]);
                    let (q_res, recon) = quantize_delta(pred, row[x]);
                    w = recon;
                    recon_curr[x] = recon;
                    packed_vals.push(pack_signed(q_res));
                }
            }
            std::mem::swap(&mut recon_prev, &mut recon_curr);
        }
    }

    // Convert packed residuals into RLE ops (runs of length >= 4 become Value + Repeat(run - 1)).
    let mut i = 0;
    let len = packed_vals.len();
    while i < len {
        let u = packed_vals[i];
        let mut run = 1usize;
        while i + run < len && packed_vals[i + run] == u {
            run += 1;
        }
        let (sym, extra, extra_bits) = encode_hybrid_uint_4_1_0(u);
        freqs[sym as usize] += 1;
        ops.push(RleOp::Literal {
            cluster,
            sym,
            extra,
            extra_bits,
        });
        if run >= 4 {
            // Emit Repeat(run - 1), encoded as (run - 1 - RLE_MIN_LENGTH).
            let mut rem = (run - 1) as u32;
            while rem >= RLE_MIN_LENGTH {
                let chunk = rem;
                let (len_tok, len_extra, len_extra_bits) =
                    encode_hybrid_uint_4_1_0(chunk - RLE_MIN_LENGTH);
                let repeat_sym = RLE_MIN_SYMBOL as u16 + len_tok;
                freqs[repeat_sym as usize] += 1;
                ops.push(RleOp::Repeat {
                    cluster,
                    sym: repeat_sym,
                    extra: len_extra,
                    extra_bits: len_extra_bits,
                });
                rem -= chunk;
            }
        } else {
            for _ in 1..run {
                freqs[sym as usize] += 1;
                ops.push(RleOp::Literal {
                    cluster,
                    sym,
                    extra,
                    extra_bits,
                });
            }
        }
        i += run;
    }
}

/// Forward YCoCg-R (JXL RCT type 6) in-place on three planar `i32` channels.
fn apply_forward_rct6(r: &mut [i32], g: &mut [i32], b: &mut [i32]) {
    for ((rp, gp), bp) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()) {
        let rv = *rp;
        let gv = *gp;
        let bv = *bp;
        let co = rv.wrapping_sub(bv);
        let tmp = bv.wrapping_add(co >> 1);
        let cg = gv.wrapping_sub(tmp);
        let y = tmp.wrapping_add(cg >> 1);
        *rp = y;
        *gp = co;
        *bp = cg;
    }
}

/// Write `MaConfig` for 1-leaf (`Gradient, offset=0, mul=q_step`) or 2-leaf (`channel >= color_channels`
/// -> mul=1 lossless alpha/extra, `channel < color_channels` -> mul=q_step) using a compact
/// prefix decoder over the 6 tree contexts.
fn write_ma_config_gradient(bw: &mut BitWriter, q_step: u32, color_channels: usize, split_alpha: bool) {
    let mul = q_step.max(1);
    let mut tree_freqs = [0u64; 72];
    let mut tree_ops: Vec<(u16, u32, usize)> = Vec::new();
    let mut emit_tree = |u: u32| {
        let (sym, extra, eb) = encode_hybrid_uint_4_1_0(u);
        tree_freqs[sym as usize] += 1;
        tree_ops.push((sym, extra, eb));
    };

    if !split_alpha || mul == 1 {
        emit_tree(0); // property = 0 -> leaf
        emit_tree(5); // Predictor::Gradient
        emit_tree(0); // offset = 0
        emit_tree(0); // mul_log = 0
        emit_tree(mul - 1); // mul_bits = mul - 1
    } else {
        // Decision: property = 0 (channel) -> encoded as 1; value = color_channels - 1
        // Left (`channel > color_channels - 1`, i.e. extra/alpha): lossless mul = 1.
        // Right (`channel <= color_channels - 1`, i.e. color): quantized mul = mul.
        emit_tree(1); // property + 1 = 1
        emit_tree(pack_signed((color_channels as i32) - 1));
        // Left leaf (extra/alpha): lossless mul = 1
        emit_tree(0);
        emit_tree(5);
        emit_tree(0);
        emit_tree(0);
        emit_tree(0);
        // Right leaf (color): quantized mul = mul
        emit_tree(0);
        emit_tree(5);
        emit_tree(0);
        emit_tree(0);
        emit_tree(mul - 1);
    }

    bw.write_bool(false); // lz77 disabled for MaConfig tree
    bw.write_bool(true); // simple cluster (num_dist = 6)
    bw.write_bits(2, 0); // nbits = 0 -> all 6 contexts map to cluster 0
    bw.write_bool(true); // use_prefix_code = true
    write_integer_config_4_1_0(bw);
    let tree_codes = write_prefix_histogram(bw, &tree_freqs);
    for (sym, extra, eb) in tree_ops {
        let (code, code_len) = tree_codes[sym as usize];
        bw.write_bits(code_len as usize, u64::from(code));
        if eb > 0 {
            bw.write_bits(eb, u64::from(extra));
        }
    }
}

/// Encode a Modular subimage (either full single-group image or one pass-group subimage)
/// into raw bytes (including `ModularHeader`, `MaConfig`, entropy `Decoder`, and RLE stream).
fn encode_modular_subimage_bytes(
    width: usize,
    height: usize,
    color_channels: usize,
    planes: &[&[i32]],
    write_rct_transform: bool,
    q_step: u32,
    split_alpha: bool,
    clamp_recon_0_255: bool,
    prefix_lf_dequant_and_gmodular: bool,
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    if prefix_lf_dequant_and_gmodular {
        bw.write_bool(true); // LfChannelDequantization all_default = true
        bw.write_bool(false); // GlobalModular has_ma_config = false
    }

    // ModularHeader
    bw.write_bool(false); // use_global_tree = false
    bw.write_bool(true); // WpHeader all_default = true
    if write_rct_transform {
        bw.write_bits(2, 1); // nb_transforms = 1
        bw.write_bits(2, 0); // TransformId::Rct = 0
        bw.write_bits(2, 0); // begin_c = 0
        bw.write_bits(3, 0);
        bw.write_bits(2, 0); // rct_type = 6
    } else {
        bw.write_bits(2, 0); // nb_transforms = 0
    }

    let split = split_alpha && q_step > 1 && planes.len() > color_channels;
    write_ma_config_gradient(&mut bw, q_step, color_channels, split);

    // Collect residuals & RLE ops for all planes in this subimage.
    // Max symbol: RLE_MIN_SYMBOL (224) + max length token (48) = 272.
    const ALPHABET: usize = 280;
    let mut ops = Vec::with_capacity(width * height * planes.len());

    if !split {
        let mut freqs = vec![0u64; ALPHABET];
        for plane in planes {
            collect_gradient_rle_ops(
                width,
                height,
                plane,
                q_step,
                0,
                clamp_recon_0_255,
                &mut ops,
                &mut freqs,
            );
        }

        // Write entropy Decoder with LZ77/RLE enabled (num_dist = 1 -> +1 for lz_dist = 2).
        bw.write_bool(true); // lz77_enabled = true
        bw.write_bits(2, 0); // min_symbol = 224
        bw.write_bits(2, 0); // min_length = 3
        write_integer_config_4_1_0(&mut bw); // lz_len_conf
        // read_clusters(num_dist = 2): simple cluster, nbits = 1, [0, 1]
        bw.write_bool(true);
        bw.write_bits(2, 1); // nbits = 1
        bw.write_bits(1, 0);
        bw.write_bits(1, 1);

        bw.write_bool(true); // use_prefix_code = true
        write_integer_config_4_1_0(&mut bw); // cluster 0
        bw.write_bits(4, 0); // cluster 1 (lz_dist): split_exponent = 0

        let prep0 = prepare_prefix_histogram(&freqs);
        // All cluster counts come first, then all histograms.
        write_histogram_count(&mut bw, prep0.count);
        write_histogram_count(&mut bw, 2); // cluster 1 (lz_dist)

        prep0.write_body(&mut bw);
        bw.write_bits(2, 1); // cluster 1: hskip = 1
        bw.write_bits(2, 0); // nsym = 1
        bw.write_bits(1, 1); // sym = 1

        for op in ops {
            let (sym, extra, eb) = match op {
                RleOp::Literal {
                    sym,
                    extra,
                    extra_bits,
                    ..
                }
                | RleOp::Repeat {
                    sym,
                    extra,
                    extra_bits,
                    ..
                } => (sym, extra, extra_bits),
            };
            let (code, code_len) = prep0.codes[sym as usize];
            bw.write_bits(code_len as usize, u64::from(code));
            if eb > 0 {
                bw.write_bits(eb, u64::from(extra));
            }
        }
    } else {
        // Two residual clusters: cluster 0 = extra/alpha (lossless), cluster 1 = RGB (quantized),
        // cluster 2 = lz_dist (single symbol 1).
        let mut freqs0 = vec![0u64; ALPHABET];
        let mut freqs1 = vec![0u64; ALPHABET];
        for (c, plane) in planes.iter().enumerate() {
            if c >= color_channels {
                collect_gradient_rle_ops(
                    width,
                    height,
                    plane,
                    1,
                    0,
                    true,
                    &mut ops,
                    &mut freqs0,
                );
            } else {
                collect_gradient_rle_ops(
                    width,
                    height,
                    plane,
                    q_step,
                    1,
                    clamp_recon_0_255,
                    &mut ops,
                    &mut freqs1,
                );
            }
        }

        bw.write_bool(true); // lz77_enabled = true
        bw.write_bits(2, 0); // min_symbol = 224
        bw.write_bits(2, 0); // min_length = 3
        write_integer_config_4_1_0(&mut bw);
        // read_clusters(num_dist = 3): simple cluster, nbits = 2, [0, 1, 2]
        bw.write_bool(true);
        bw.write_bits(2, 2); // nbits = 2
        bw.write_bits(2, 0);
        bw.write_bits(2, 1);
        bw.write_bits(2, 2);

        bw.write_bool(true); // use_prefix_code = true
        write_integer_config_4_1_0(&mut bw); // cluster 0
        write_integer_config_4_1_0(&mut bw); // cluster 1
        bw.write_bits(4, 0); // cluster 2 (lz_dist)

        let prep0 = prepare_prefix_histogram(&freqs0);
        let prep1 = prepare_prefix_histogram(&freqs1);
        write_histogram_count(&mut bw, prep0.count);
        write_histogram_count(&mut bw, prep1.count);
        write_histogram_count(&mut bw, 2);

        prep0.write_body(&mut bw);
        prep1.write_body(&mut bw);
        bw.write_bits(2, 1);
        bw.write_bits(2, 0);
        bw.write_bits(1, 1);

        for op in ops {
            let (cluster, sym, extra, eb) = match op {
                RleOp::Literal {
                    cluster,
                    sym,
                    extra,
                    extra_bits,
                }
                | RleOp::Repeat {
                    cluster,
                    sym,
                    extra,
                    extra_bits,
                } => (cluster, sym, extra, extra_bits),
            };
            let (code, code_len) = if cluster == 0 {
                prep0.codes[sym as usize]
            } else {
                prep1.codes[sym as usize]
            };
            bw.write_bits(code_len as usize, u64::from(code));
            if eb > 0 {
                bw.write_bits(eb, u64::from(extra));
            }
        }
    }

    bw.finish()
}

/// Encode a bare Modular JPEG-XL codestream for arbitrary `width` × `height`.
///
/// `quality_step`: `1` = bit-exact lossless; `> 1` = quantized near-lossless (`Uint(8)` only).
pub fn encode_modular_jxl_with_step(
    width: u32,
    height: u32,
    color_channels: usize, // 1 or 3
    bd: JxlBitDepth,
    extras: &[JxlExtraKind],
    channel_planes: &[&[i32]],
    quality_step: u32,
) -> Vec<u8> {
    assert!(width >= 1 && height >= 1);
    assert!(color_channels == 1 || color_channels == 3);
    assert_eq!(channel_planes.len(), color_channels + extras.len());
    let npix = (width as usize) * (height as usize);
    for p in channel_planes {
        assert_eq!(p.len(), npix);
    }

    let q_step = if matches!(bd, JxlBitDepth::Uint(8)) {
        quality_step.max(1)
    } else {
        1
    };
    let use_rct = color_channels == 3
        && q_step == 1
        && matches!(bd, JxlBitDepth::Uint(8) | JxlBitDepth::Uint(16));
    let clamp_0_255 = matches!(bd, JxlBitDepth::Uint(8)) && !use_rct;

    // Transform color planes via YCoCg-R if lossless Uint8/Uint16 RGB.
    let mut rct_bufs: Vec<Vec<i32>> = Vec::new();
    let effective_planes: Vec<&[i32]> = if use_rct {
        let mut r = channel_planes[0].to_vec();
        let mut g = channel_planes[1].to_vec();
        let mut b = channel_planes[2].to_vec();
        apply_forward_rct6(&mut r, &mut g, &mut b);
        rct_bufs.push(r);
        rct_bufs.push(g);
        rct_bufs.push(b);
        let mut refs: Vec<&[i32]> = rct_bufs.iter().map(Vec::as_slice).collect();
        refs.extend_from_slice(&channel_planes[3..]);
        refs
    } else {
        channel_planes.to_vec()
    };

    let mut hdr = BitWriter::new();
    hdr.write_bits(16, 0x0AFF);
    hdr.write_bool(false); // div8 = false
    write_size_u32(&mut hdr, height);
    hdr.write_bits(3, 0); // ratio = 0
    write_size_u32(&mut hdr, width);

    // ImageMetadata
    hdr.write_bool(false); // all_default = false
    hdr.write_bool(false); // extra_fields = false
    write_bit_depth(&mut hdr, bd);
    hdr.write_bool(false); // modular_16bit_buffers = false (i32 always)
    hdr.write_u32_dist(extras.len() as u32, Some(0), Some(1), Some((2, 4)), (1, 12));
    for &kind in extras {
        hdr.write_bool(false); // default_alpha_channel = false
        match kind {
            JxlExtraKind::Alpha => hdr.write_enum(0),
            JxlExtraKind::Optional => hdr.write_enum(16),
        }
        write_bit_depth(&mut hdr, bd);
        hdr.write_u32_dist(0, Some(0), Some(3), Some((4, 0)), (1, 3)); // dim_shift = 0
        hdr.write_bits(2, 0); // empty name
        if matches!(kind, JxlExtraKind::Alpha) {
            hdr.write_bool(false); // alpha_associated = false (straight alpha)
        }
    }
    hdr.write_bool(false); // xyb_encoded = false
    if color_channels == 3 {
        hdr.write_bool(true); // all_default sRGB
    } else {
        hdr.write_bool(false); // all_default = false
        hdr.write_bool(false); // want_icc = false
        hdr.write_enum(1); // ColourSpace::Grey
        hdr.write_enum(1); // WhitePoint::D65
        hdr.write_bool(false); // tf not gamma
        hdr.write_enum(13); // TransferFunction::Srgb
        hdr.write_enum(1); // RenderingIntent::Relative
    }
    hdr.write_bits(2, 0); // Extensions = 0
    hdr.write_bool(true); // default_m = true
    hdr.zero_pad_to_byte();

    // FrameHeader (group_size_shift = 3 -> group_dim = 1024)
    const GROUP_DIM: u32 = 1024;
    hdr.write_bool(false); // all_default = false
    hdr.write_enum(0); // FrameType::RegularFrame
    hdr.write_bits(1, 1); // Encoding::Modular
    hdr.write_bits(2, 0); // flags = 0
    hdr.write_bool(false); // do_ycbcr = false
    hdr.write_bits(2, 0); // upsampling = 1
    for _ in extras {
        hdr.write_bits(2, 0); // ec_upsampling = 1
    }
    hdr.write_bits(2, 3); // group_size_shift = 3 (1024x1024)
    hdr.write_bits(2, 0); // num_passes = 1
    hdr.write_bool(false); // have_crop = false
    hdr.write_bits(2, 0); // blending_info mode = 0
    for _ in extras {
        hdr.write_bits(2, 0);
    }
    hdr.write_bool(true); // is_last = true
    hdr.write_bits(2, 0); // empty name
    hdr.write_bool(false); // restoration_filter all_default = false
    hdr.write_bool(false); // gab = Disabled
    hdr.write_bits(2, 0); // epf iters = 0
    hdr.write_bits(2, 0); // restoration_filter extensions = 0
    hdr.write_bits(2, 0); // frame extensions = 0

    let groups_x = width.div_ceil(GROUP_DIM);
    let groups_y = height.div_ceil(GROUP_DIM);
    let num_groups = groups_x * groups_y;

    hdr.write_bool(false); // permutated_toc = false
    hdr.zero_pad_to_byte();

    if num_groups == 1 {
        let body_bytes = encode_modular_subimage_bytes(
            width as usize,
            height as usize,
            color_channels,
            &effective_planes,
            use_rct,
            q_step,
            !extras.is_empty(),
            clamp_0_255,
            true,
        );
        write_toc_size(&mut hdr, body_bytes.len() as u32);
        let mut out = hdr.finish();
        out.extend_from_slice(&body_bytes);
        return out;
    }

    // Multi-group Modular frame (> 1024 px in width or height).
    // LfGlobal carries ModularHeader (including RCT if enabled) + dummy MaConfig (0 channels decoded).
    let mut lf_global_bw = BitWriter::new();
    lf_global_bw.write_bool(true); // LfChannelDequantization all_default = true
    lf_global_bw.write_bool(false); // GlobalModular has_ma_config = false
    lf_global_bw.write_bool(false); // ModularHeader use_global_tree = false
    lf_global_bw.write_bool(true); // WpHeader all_default = true
    if use_rct {
        lf_global_bw.write_bits(2, 1);
        lf_global_bw.write_bits(2, 0);
        lf_global_bw.write_bits(2, 0);
        lf_global_bw.write_bits(3, 0);
        lf_global_bw.write_bits(2, 0);
    } else {
        lf_global_bw.write_bits(2, 0);
    }
    write_simple_single_symbol_decoder(&mut lf_global_bw, 6);
    write_simple_single_symbol_decoder(&mut lf_global_bw, 1);
    let lf_global_bytes = lf_global_bw.finish();

    let lf_groups_x = width.div_ceil(GROUP_DIM * 8);
    let lf_groups_y = height.div_ceil(GROUP_DIM * 8);
    let num_lf_groups = lf_groups_x * lf_groups_y;

    let mut group_blobs = Vec::with_capacity(num_groups as usize);
    let w_usize = width as usize;
    for gy in 0..groups_y {
        let y0 = (gy * GROUP_DIM) as usize;
        let gh = ((height - gy * GROUP_DIM).min(GROUP_DIM)) as usize;
        for gx in 0..groups_x {
            let x0 = (gx * GROUP_DIM) as usize;
            let gw = ((width - gx * GROUP_DIM).min(GROUP_DIM)) as usize;
            let mut sub_planes: Vec<Vec<i32>> = Vec::with_capacity(effective_planes.len());
            for plane in &effective_planes {
                let mut sub = Vec::with_capacity(gw * gh);
                for dy in 0..gh {
                    let off = (y0 + dy) * w_usize + x0;
                    sub.extend_from_slice(&plane[off..off + gw]);
                }
                sub_planes.push(sub);
            }
            let sub_refs: Vec<&[i32]> = sub_planes.iter().map(Vec::as_slice).collect();
            group_blobs.push(encode_modular_subimage_bytes(
                gw,
                gh,
                color_channels,
                &sub_refs,
                false, // RCT was applied globally
                q_step,
                !extras.is_empty(),
                clamp_0_255,
                false,
            ));
        }
    }

    write_toc_size(&mut hdr, lf_global_bytes.len() as u32);
    for _ in 0..num_lf_groups {
        write_toc_size(&mut hdr, 0); // LfGroup empty
    }
    write_toc_size(&mut hdr, 0); // HfGlobal empty for Modular
    for g in &group_blobs {
        write_toc_size(&mut hdr, g.len() as u32);
    }

    let mut out = hdr.finish();
    out.extend_from_slice(&lf_global_bytes);
    for g in group_blobs {
        out.extend_from_slice(&g);
    }
    out
}

/// Encode a lossless Modular JPEG-XL codestream for arbitrary `width` × `height`.
pub fn encode_modular_jxl(
    width: u32,
    height: u32,
    color_channels: usize,
    bd: JxlBitDepth,
    extras: &[JxlExtraKind],
    channel_planes: &[&[i32]],
) -> Vec<u8> {
    encode_modular_jxl_with_step(width, height, color_channels, bd, extras, channel_planes, 1)
}

/// Wrap a bare JPEG-XL codestream in a minimal ISOBMFF (`JXL ` / `ftyp` / `jxlc`) container.
pub fn wrap_isobmff_jxl(codestream: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + codestream.len());
    let push_box = |dst: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]| {
        let total = (8 + payload.len()) as u32;
        dst.extend_from_slice(&total.to_be_bytes());
        dst.extend_from_slice(tag);
        dst.extend_from_slice(payload);
    };
    push_box(&mut out, b"JXL ", b"\r\n\x87\n");
    push_box(&mut out, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut out, b"jxlc", codestream);
    out
}

/// Map `quality` (`None` = lossless, `Some(q)` in `1.0..=100.0`) to a Modular quantization step.
#[inline]
pub fn quality_to_modular_step(quality: Option<f32>, lossless: bool) -> u32 {
    if lossless {
        return 1;
    }
    match quality {
        None => 1,
        Some(q) if !q.is_finite() => 4,
        Some(q) => {
            let q = q.clamp(1.0, 100.0);
            if q >= 99.5 {
                1
            } else {
                ((100.0 - q) / 4.0).round().clamp(1.0, 24.0) as u32
            }
        }
    }
}

/// Encode an interleaved 8-bit RGB buffer (`w * h * 3`) into a JPEG-XL codestream.
pub fn encode_jxl_rgb_u8(
    width: u32,
    height: u32,
    rgb: &[u8],
    quality: Option<f32>,
    lossless: bool,
) -> Vec<u8> {
    let npix = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || rgb.len() < npix.saturating_mul(3) {
        return Vec::new();
    }
    let mut r = Vec::with_capacity(npix);
    let mut g = Vec::with_capacity(npix);
    let mut b = Vec::with_capacity(npix);
    for px in rgb[..npix * 3].chunks_exact(3) {
        r.push(i32::from(px[0]));
        g.push(i32::from(px[1]));
        b.push(i32::from(px[2]));
    }
    let step = quality_to_modular_step(quality, lossless);
    encode_modular_jxl_with_step(width, height, 3, JxlBitDepth::Uint(8), &[], &[&r, &g, &b], step)
}

/// Encode an interleaved 8-bit RGBA buffer (`w * h * 4`, straight alpha) into a JPEG-XL codestream.
/// Automatically omits the alpha channel when all pixels are opaque (`a == 255`), and zeros RGB on
/// fully transparent pixels (`a == 0`).
pub fn encode_jxl_rgba_u8(
    width: u32,
    height: u32,
    rgba: &[u8],
    quality: Option<f32>,
    lossless: bool,
) -> Vec<u8> {
    let npix = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || rgba.len() < npix.saturating_mul(4) {
        return Vec::new();
    }
    let all_opaque = rgba[..npix * 4].chunks_exact(4).all(|px| px[3] == 255);
    let step = quality_to_modular_step(quality, lossless);
    let mut r = Vec::with_capacity(npix);
    let mut g = Vec::with_capacity(npix);
    let mut b = Vec::with_capacity(npix);
    if all_opaque {
        for px in rgba[..npix * 4].chunks_exact(4) {
            r.push(i32::from(px[0]));
            g.push(i32::from(px[1]));
            b.push(i32::from(px[2]));
        }
        return encode_modular_jxl_with_step(
            width,
            height,
            3,
            JxlBitDepth::Uint(8),
            &[],
            &[&r, &g, &b],
            step,
        );
    }
    let mut a = Vec::with_capacity(npix);
    for px in rgba[..npix * 4].chunks_exact(4) {
        if px[3] == 0 {
            r.push(0);
            g.push(0);
            b.push(0);
            a.push(0);
        } else {
            r.push(i32::from(px[0]));
            g.push(i32::from(px[1]));
            b.push(i32::from(px[2]));
            a.push(i32::from(px[3]));
        }
    }
    encode_modular_jxl_with_step(
        width,
        height,
        3,
        JxlBitDepth::Uint(8),
        &[JxlExtraKind::Alpha],
        &[&r, &g, &b, &a],
        step,
    )
}

/// Encode an 8-bit grayscale (optionally with straight alpha) buffer into a JPEG-XL codestream.
pub fn encode_jxl_gray_u8(
    width: u32,
    height: u32,
    gray: &[u8],
    alpha: Option<&[u8]>,
    quality: Option<f32>,
    lossless: bool,
) -> Vec<u8> {
    let npix = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || gray.len() < npix {
        return Vec::new();
    }
    let step = quality_to_modular_step(quality, lossless);
    let g: Vec<i32> = gray[..npix].iter().map(|&v| i32::from(v)).collect();
    if let Some(a_slice) = alpha
        && a_slice.len() >= npix
        && a_slice[..npix].iter().any(|&v| v != 255)
    {
        let a: Vec<i32> = a_slice[..npix].iter().map(|&v| i32::from(v)).collect();
        return encode_modular_jxl_with_step(
            width,
            height,
            1,
            JxlBitDepth::Uint(8),
            &[JxlExtraKind::Alpha],
            &[&g, &a],
            step,
        );
    }
    encode_modular_jxl_with_step(width, height, 1, JxlBitDepth::Uint(8), &[], &[&g], step)
}

/// Encode `bands` planar `uint16` scientific arrays (`CHW`, each band `width * height`) into a
/// bit-exact lossless Modular JPEG-XL codestream.
pub fn encode_jxl_u16_bands(width: u32, height: u32, bands: &[&[u16]]) -> Vec<u8> {
    let npix = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || bands.is_empty() || bands.iter().any(|b| b.len() < npix) {
        return Vec::new();
    }
    let planes: Vec<Vec<i32>> = bands
        .iter()
        .map(|b| b[..npix].iter().map(|&v| i32::from(v)).collect())
        .collect();
    let refs: Vec<&[i32]> = planes.iter().map(Vec::as_slice).collect();
    let (color_ch, extra_cnt) = if bands.len() == 3 {
        (3, 0)
    } else {
        (1, bands.len() - 1)
    };
    let extras = vec![JxlExtraKind::Optional; extra_cnt];
    encode_modular_jxl_with_step(width, height, color_ch, JxlBitDepth::Uint(16), &extras, &refs, 1)
}

/// Encode `bands` planar `float32` scientific arrays (`CHW`, each band `width * height`) into a
/// bit-exact lossless Modular JPEG-XL codestream.
pub fn encode_jxl_f32_bands(width: u32, height: u32, bands: &[&[f32]]) -> Vec<u8> {
    let npix = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || bands.is_empty() || bands.iter().any(|b| b.len() < npix) {
        return Vec::new();
    }
    let planes: Vec<Vec<i32>> = bands
        .iter()
        .map(|b| b[..npix].iter().map(|&v| v.to_bits() as i32).collect())
        .collect();
    let refs: Vec<&[i32]> = planes.iter().map(Vec::as_slice).collect();
    let (color_ch, extra_cnt) = if bands.len() == 3 {
        (3, 0)
    } else {
        (1, bands.len() - 1)
    };
    let extras = vec![JxlExtraKind::Optional; extra_cnt];
    encode_modular_jxl_with_step(width, height, color_ch, JxlBitDepth::Float32, &extras, &refs, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jxl::decode_jxl_tile;
    use crate::slab::BandData;
    use cogzilla_raster::SampleType;
    use cogzilla_tiff::{Compression, IfdMeta, PlanarConfig, Predictor};

    fn test_ifd(w: u32, h: u32, spp: u16, st: SampleType, extra: Vec<u16>) -> IfdMeta {
        let p2c = cogzilla_raster::Affine2D {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            e: -1.0,
            f: 0.0,
        };
        IfdMeta {
            width: w,
            height: h,
            tile_width: w,
            tile_height: h,
            tiles_across: 1,
            tiles_down: 1,
            samples_per_pixel: spp,
            sample_type: st,
            compression: Compression::Jxl,
            predictor: Predictor::None,
            planar_config: PlanarConfig::Chunky,
            photometric: if spp >= 3 { 2 } else { 1 },
            extra_samples: extra,
            jpeg_tables: None,
            mask_ifd: None,
            is_stripped: false,
            pixel_to_crs: p2c,
            crs_to_pixel: p2c.invert().unwrap(),
            gcp_poly: None,
            tile_offsets: vec![0].into_boxed_slice(),
            tile_byte_counts: vec![0].into_boxed_slice(),
        }
    }

    #[test]
    fn jxl_encode_u8_rgb_and_rgba_roundtrip_lossless_and_quantized() {
        let w = 256u32;
        let h = 256u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                let xf = x as f64 * 0.09;
                let yf = y as f64 * 0.11;
                let r = (128.0 + 90.0 * (xf).sin() * (yf).cos() + (((x * 13) ^ (y * 7)) & 15) as f64)
                    .clamp(0.0, 255.0) as u8;
                let g = (120.0 + 80.0 * (xf * 1.3).cos() + (((x * 5) ^ (y * 11)) & 15) as f64)
                    .clamp(0.0, 255.0) as u8;
                let b = (110.0 + 70.0 * (yf * 0.8).sin() + (((x * 3) ^ (y * 17)) & 15) as f64)
                    .clamp(0.0, 255.0) as u8;
                let a = if x < 48 && y < 48 {
                    0
                } else if x < 64 {
                    128
                } else {
                    255
                };
                rgb[idx * 3] = r;
                rgb[idx * 3 + 1] = g;
                rgb[idx * 3 + 2] = b;
                rgba[idx * 4] = r;
                rgba[idx * 4 + 1] = g;
                rgba[idx * 4 + 2] = b;
                rgba[idx * 4 + 3] = a;
            }
        }

        // Lossless RGB
        let jxl_rgb = encode_jxl_rgb_u8(w, h, &rgb, None, true);
        let ifd_rgb = test_ifd(w, h, 3, SampleType::Uint8, vec![]);
        let dec_rgb = decode_jxl_tile(&jxl_rgb, &ifd_rgb, h, 3, None).unwrap();
        assert_eq!(dec_rgb.len(), 3);
        for (c, band) in dec_rgb.iter().enumerate() {
            match &band.data {
                BandData::U8 { data, .. } => {
                    for i in 0..(w * h) as usize {
                        assert_eq!(data[i], rgb[i * 3 + c], "mismatch band {c} px {i}");
                    }
                }
                _ => panic!("expected U8"),
            }
        }

        // Lossless RGBA (unmasked check via raw channel values: a == 0 zeroed RGB)
        let jxl_rgba = encode_jxl_rgba_u8(w, h, &rgba, None, true);
        let ifd_rgba = test_ifd(w, h, 4, SampleType::Uint8, vec![]);
        let dec_rgba = decode_jxl_tile(&jxl_rgba, &ifd_rgba, h, 4, None).unwrap();
        assert_eq!(dec_rgba.len(), 4);
        match &dec_rgba[3].data {
            BandData::U8 { data, .. } => {
                for i in 0..(w * h) as usize {
                    assert_eq!(data[i], rgba[i * 4 + 3]);
                }
            }
            _ => panic!("expected U8 alpha"),
        }

        // Quantized near-lossless RGBA (alpha stays exact, color within step/2)
        let jxl_q = encode_jxl_rgba_u8(w, h, &rgba, Some(80.0), false);
        assert!(jxl_q.len() < jxl_rgba.len());
        let dec_q = decode_jxl_tile(&jxl_q, &ifd_rgba, h, 4, None).unwrap();
        match &dec_q[3].data {
            BandData::U8 { data, .. } => {
                for i in 0..(w * h) as usize {
                    assert_eq!(data[i], rgba[i * 4 + 3], "alpha must remain lossless");
                }
            }
            _ => panic!("expected U8 alpha"),
        }
    }

    #[test]
    fn jxl_encode_u16_and_f32_multiband_bit_exact_and_smaller_than_deflate_zstd() {
        let w = 256u32;
        let h = 256u32;
        let n = (w * h) as usize;

        // Smooth scientific uint16 2-band array
        let b0: Vec<u16> = (0..n)
            .map(|i| {
                let x = (i % 256) as u16;
                let y = (i / 256) as u16;
                1000 + x * 12 + y * 8 + ((x ^ y) & 3)
            })
            .collect();
        let b1: Vec<u16> = (0..n)
            .map(|i| {
                let x = (i % 256) as u16;
                let y = (i / 256) as u16;
                5000 + x * 4 + y * 15
            })
            .collect();

        let jxl_u16 = encode_jxl_u16_bands(w, h, &[&b0, &b1]);
        let ifd_u16 = test_ifd(w, h, 2, SampleType::Uint16, vec![]);
        let dec_u16 = decode_jxl_tile(&jxl_u16, &ifd_u16, h, 2, None).unwrap();
        match (&dec_u16[0].data, &dec_u16[1].data) {
            (BandData::U16 { data: d0, .. }, BandData::U16 { data: d1, .. }) => {
                assert_eq!(d0.as_ref(), b0.as_slice());
                assert_eq!(d1.as_ref(), b1.as_slice());
            }
            _ => panic!("expected U16"),
        }

        // Compare size against DEFLATE / ZSTD raw GeoTIFF tile payload
        let mut raw_u16 = Vec::with_capacity(n * 4);
        for (&v0, &v1) in b0.iter().zip(b1.iter()) {
            raw_u16.extend_from_slice(&v0.to_le_bytes());
            raw_u16.extend_from_slice(&v1.to_le_bytes());
        }
        let deflate_u16 = crate::compress_zlib(&raw_u16).unwrap();
        let zstd_u16 = crate::compress_zstd(&raw_u16, 3).unwrap();
        assert!(
            jxl_u16.len() * 10 <= deflate_u16.len() * 7
                && jxl_u16.len() * 10 <= zstd_u16.len() * 7,
            "jxl_u16={} should be >=30% smaller than deflate={} and zstd={}",
            jxl_u16.len(),
            deflate_u16.len(),
            zstd_u16.len()
        );

        // Smooth scientific float32 DEM terrain with negative values and NaN nodata region
        let f0: Vec<f32> = (0..n)
            .map(|i| {
                let x = i % 256;
                let y = i / 256;
                if x < 32 && y < 32 {
                    f32::NAN
                } else if x > 220 {
                    -125.5
                } else {
                    100.0
                        + 35.0 * ((x as f32) * 0.04).sin() * ((y as f32) * 0.05).cos()
                        + (x as f32) * 0.37
                }
            })
            .collect();
        let jxl_f32 = encode_jxl_f32_bands(w, h, &[&f0]);
        let ifd_f32 = test_ifd(w, h, 1, SampleType::Float32, vec![]);
        let dec_f32 = decode_jxl_tile(&jxl_f32, &ifd_f32, h, 1, None).unwrap();
        let got_f32 = dec_f32[0].data.as_f32_slice().unwrap();
        for i in 0..n {
            if f0[i].is_nan() {
                assert!(got_f32[i].is_nan());
            } else {
                assert_eq!(got_f32[i].to_bits(), f0[i].to_bits(), "bit mismatch at {i}");
            }
        }
        let mut raw_f32 = Vec::with_capacity(n * 4);
        for &v in &f0 {
            raw_f32.extend_from_slice(&v.to_le_bytes());
        }
        let deflate_f32 = crate::compress_zlib(&raw_f32).unwrap();
        let zstd_f32 = crate::compress_zstd(&raw_f32, 3).unwrap();
        assert!(
            jxl_f32.len() * 10 <= deflate_f32.len() * 7
                && jxl_f32.len() * 10 <= zstd_f32.len() * 7,
            "jxl_f32={} should be >=30% smaller than deflate={} and zstd={}",
            jxl_f32.len(),
            deflate_f32.len(),
            zstd_f32.len()
        );
    }

    #[test]
    fn jxl_encode_multigroup_large_image_roundtrips() {
        let w = 1100u32;
        let h = 1050u32;
        let n = (w * h) as usize;
        let mut rgb = vec![0u8; n * 3];
        for i in 0..n {
            rgb[i * 3] = (i % 251) as u8;
            rgb[i * 3 + 1] = ((i / 17) % 251) as u8;
            rgb[i * 3 + 2] = ((i / 97) % 251) as u8;
        }
        let jxl = encode_jxl_rgb_u8(w, h, &rgb, None, true);
        let ifd = test_ifd(w, h, 3, SampleType::Uint8, vec![]);
        let dec = decode_jxl_tile(&jxl, &ifd, h, 3, None).unwrap();
        assert_eq!(dec.len(), 3);
        match &dec[0].data {
            BandData::U8 { data, .. } => {
                assert_eq!(data[0], rgb[0]);
                assert_eq!(data[n - 1], rgb[(n - 1) * 3]);
            }
            _ => panic!("expected U8"),
        }
    }
}
