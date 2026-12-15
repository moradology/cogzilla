//! Interleaved baseline YCbCr 4:2:0 only (#2995). zune-jpeg 0.4.21
//! reverses the last horizontal weights and rounds between filter passes.
//! Its public YCbCr output is already upsampled, and its 12-bit IDCT
//! constants can leave two RGB levels of error even with correct filtering.
//! Keep zune for header validation and as fallback for other streams.

use std::rc::Rc;

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// First four rows of the 8-point cosine transform, expanded from
// libjpeg ISLOW's 13-bit rounded butterfly factors. The other four
// mirror these with the odd frequencies negated.
#[inline(always)]
fn transform([a, b, c, d, e, f, g, h]: [i32; 8], shift: u32) -> [i32; 8] {
    let p = (a + e) * 8192 + (1 << (shift - 1));
    let q = (a - e) * 8192 + (1 << (shift - 1));
    let r = 10703 * c + 4433 * g;
    let s = 4433 * c - 10704 * g;
    let even = [p + r, q + s, q - s, p - r];
    let odd = [
        11363 * b + 9633 * d + 6437 * f + 2260 * h,
        9633 * b - 2259 * d - 11362 * f - 6436 * h,
        6437 * b - 11362 * d + 2261 * f + 9633 * h,
        2260 * b - 6436 * d + 9633 * f - 11363 * h,
    ];
    let mut out = [0; 8];
    for i in 0..4 {
        out[i] = (even[i] + odd[i]) >> shift;
        out[7 - i] = (even[i] - odd[i]) >> shift;
    }
    out
}

// Transpose between passes so both transforms run down contiguous
// groups of eight columns, with two fractional bits carried into pass two.
#[inline]
fn pass(block: &[i32; 64], shift: u32) -> [i32; 64] {
    let mut out = [0; 64];
    for x in 0..8 {
        let col = transform(std::array::from_fn(|y| block[y * 8 + x]), shift);
        out[x * 8..][..8].copy_from_slice(&col);
    }
    out
}

fn idct(block: &[i32; 64]) -> [u8; 64] {
    let rows = pass(block, 11);
    pass(&rows, 18).map(|v| (v + 128).clamp(0, 255) as u8)
}

struct Bits<'a> {
    data: &'a [u8],
    // Unread entropy bits are left aligned. Never consume a marker
    // when looking ahead near an EOI or restart boundary.
    word: u64,
    left: u8,
}

impl Bits<'_> {
    #[inline]
    fn refill(&mut self) {
        if self.left >= 27 {
            return;
        }
        if let Some(bytes) = self.data.first_chunk::<4>()
            && !bytes.contains(&0xff)
        {
            self.word |= u64::from(u32::from_be_bytes(*bytes)) << (32 - self.left);
            self.data = &self.data[4..];
            self.left += 32;
            return;
        }
        while self.left < 27 {
            let Some((&byte, rest)) = self.data.split_first() else {
                break;
            };
            self.data = if byte == 0xff {
                let Some(rest) = rest.strip_prefix(&[0]) else {
                    break;
                };
                rest
            } else {
                rest
            };
            self.word |= u64::from(byte) << (56 - self.left);
            self.left += 8;
        }
    }

    fn consume(&mut self, n: u8) -> Option<()> {
        self.left = self.left.checked_sub(n)?;
        self.word <<= n;
        Some(())
    }

    fn signed(&mut self, size: u8) -> Option<i32> {
        if size == 0 {
            return Some(0);
        }
        if size > 11 {
            return None;
        }
        let n = (self.word >> (64 - size)) as i32;
        self.consume(size)?;
        Some(extend(n, size))
    }
}

fn extend(n: i32, size: u8) -> i32 {
    if n < 1 << (size - 1) {
        n - ((1 << size) - 1)
    } else {
        n
    }
}

const LOOKUP: usize = 10;

struct Huffman<'a> {
    fast: [(u8, u8, i16); 1 << LOOKUP],
    // Exclusive upper code and symbol offset for longer prefixes.
    long: [(usize, usize); 16 - LOOKUP],
    symbols: &'a [u8],
}

impl<'a> Huffman<'a> {
    fn new(counts: &[u8], symbols: &'a [u8]) -> Option<Self> {
        let mut table = Self {
            fast: [(0, 0, 0); 1 << LOOKUP],
            long: [(0, 0); 16 - LOOKUP],
            symbols,
        };
        let mut code = 0;
        let mut base = 0;
        for (i, &count) in counts.iter().enumerate() {
            let len = i + 1;
            let end = code + usize::from(count);
            if end > 1 << len {
                return None;
            }
            if len <= LOOKUP {
                let shift = LOOKUP - len;
                for c in code..end {
                    let symbol = symbols[base + c - code];
                    let size = usize::from(symbol & 15);
                    let start = c << shift;
                    let entries = &mut table.fast[start..(c + 1) << shift];
                    // Fold short magnitudes into the prefix lookup. Zero
                    // marks a symbol whose amplitude still needs decoding.
                    if size > 0 && size <= shift {
                        for (suffix, entry) in entries.iter_mut().enumerate() {
                            let n = (suffix >> (shift - size)) as i32;
                            let value = extend(n, size as u8) as i16;
                            *entry = (symbol, (len + size) as u8, value);
                        }
                    } else {
                        entries.fill((symbol, len as u8, 0));
                    }
                }
            } else {
                table.long[i - LOOKUP] = (end, code - base);
            }
            base += usize::from(count);
            code = end * 2;
        }
        Some(table)
    }

    #[inline]
    fn read(&self, bits: &mut Bits<'_>) -> Option<(u8, i32)> {
        // A code plus its magnitude needs at most 16 + 11 bits.
        bits.refill();
        let (symbol, len, value) = self.fast[(bits.word >> (64 - LOOKUP)) as usize];
        if len != 0 {
            bits.consume(len)?;
            let amplitude = if value == 0 {
                bits.signed(symbol & 15)?
            } else {
                i32::from(value)
            };
            return Some((symbol, amplitude));
        }
        for (i, &(end, offset)) in self.long.iter().enumerate() {
            let len = LOOKUP + 1 + i;
            let code = (bits.word >> (64 - len)) as usize;
            if code < end {
                bits.consume(len as u8)?;
                let symbol = *self.symbols.get(code.checked_sub(offset)?)?;
                return Some((symbol, bits.signed(symbol & 15)?));
            }
        }
        None
    }
}

struct Component<'a> {
    quant: &'a [u8],
    dc: Rc<Huffman<'a>>,
    ac: Rc<Huffman<'a>>,
    predictor: i32,
}

impl Component<'_> {
    fn block(&mut self, bits: &mut Bits<'_>) -> Option<[u8; 64]> {
        let (category, value) = self.dc.read(bits)?;
        if category > 11 {
            return None;
        }
        self.predictor += value;
        // Bound the accumulated DC term before dequantization, even on
        // corrupt input. An 8-bit block averages between -128 and 127.
        if !(-1024..=1024).contains(&self.predictor) {
            return None;
        }
        let mut coeff = [0; 64];
        coeff[0] = self.predictor * i32::from(*self.quant.first()?);

        let mut k = 1;
        while k < 64 {
            let (rs, value) = self.ac.read(bits)?;
            if rs == 0 {
                if k == 1 {
                    return Some([(((coeff[0] + 4) >> 3) + 128).clamp(0, 255) as u8; 64]);
                }
                break;
            }
            if rs == 0xf0 {
                k += 16;
                if k > 64 {
                    return None;
                }
                continue;
            }
            let size = rs & 15;
            if !(1..=10).contains(&size) {
                return None;
            }
            k += usize::from(rs >> 4);
            let z = *ZIGZAG.get(k)?;
            coeff[z] = value * i32::from(*self.quant.get(k)?);

            k += 1;
        }
        // Bound both i32 passes even for corrupt coefficients. The largest
        // factor is 11363, so the second pass including rounding fits in
        // 11363 * (32000 * 11363 / 2048 + 8) + 131072 < i32::MAX.
        if coeff.iter().map(|v| v.abs()).sum::<i32>() > 32000 {
            return None;
        }
        Some(idct(&coeff))
    }
}

fn scan(
    mut src: &[u8],
    width: usize,
    height: usize,
) -> Option<([Component<'_>; 3], Bits<'_>, usize)> {
    src = src.strip_prefix(&[0xff, 0xd8])?;
    let mut quant = [None; 4];
    let mut dc = [None, None, None, None];
    let mut ac = dc.clone();
    let mut frame = None;
    let mut restart = 0;
    loop {
        src = src.strip_prefix(&[0xff])?;
        while src.first() == Some(&0xff) {
            src = &src[1..];
        }
        let marker = *src.split_off_first()?;
        let len = u16::from_be_bytes(src.split_off(..2)?.try_into().ok()?);
        let mut body = src.split_off(..usize::from(len.checked_sub(2)?))?;
        match marker {
            0xc0 if frame.is_none()
                && matches!(body, [8, _, _, _, _, 3, 1, 0x22, _, 2, 0x11, _, 3, 0x11, _]) =>
            {
                let h = u16::from_be_bytes([body[1], body[2]]);
                let w = u16::from_be_bytes([body[3], body[4]]);
                if (usize::from(w), usize::from(h)) != (width, height) {
                    return None;
                }
                frame = Some(body)
            }
            0xdb => {
                while !body.is_empty() {
                    let id = *body.split_off_first()?;
                    *quant.get_mut(id as usize)? = Some(body.split_off(..64)?);
                }
            }
            0xc4 => {
                while !body.is_empty() {
                    let id = *body.split_off_first()?;
                    let tables = match id >> 4 {
                        0 => &mut dc,
                        1 => &mut ac,
                        _ => return None,
                    };
                    let counts = body.split_off(..16)?;
                    let n = counts.iter().map(|&c| usize::from(c)).sum::<usize>();
                    if n > 256 {
                        return None;
                    }
                    *tables.get_mut((id & 15) as usize)? =
                        Some(Rc::new(Huffman::new(counts, body.split_off(..n)?)?));
                }
            }
            0xdd => restart = usize::from(u16::from_be_bytes(body.try_into().ok()?)),
            0xda if matches!(body, [3, 1, _, 2, _, 3, _, 0, 63, 0]) => {
                let component = |i: usize| {
                    let selector = body[2 + i * 2];
                    Some(Component {
                        quant: (*quant.get(frame?[8 + i * 3] as usize)?)?,
                        dc: dc.get((selector >> 4) as usize)?.clone()?,
                        ac: ac.get((selector & 15) as usize)?.clone()?,
                        predictor: 0,
                    })
                };
                return Some((
                    [component(0)?, component(1)?, component(2)?],
                    Bits {
                        data: src,
                        word: 0,
                        left: 0,
                    },
                    restart,
                ));
            }
            0xe0..=0xef | 0xfe => (),
            _ => return None,
        }
    }
}

/// The caller has already checked the frame dimensions and RGB byte limit.
/// Return None to let the original decoder handle unsupported or incomplete
/// streams. The caller must overwrite the destination on fallback.
pub(super) fn decode(
    src: &[u8],
    width: usize,
    height: usize,
    dst: &mut [u8],
    stride: usize,
) -> Option<()> {
    if stride == 0 {
        return None;
    }
    let (mut components, mut bits, restart) = scan(src, width, height)?;
    // Store luma directly in the destination's R slots. Keep both chroma
    // planes at native resolution so the filter crosses MCU boundaries.
    let cw = width.div_ceil(2);
    let mut uv = vec![[0; 2]; cw * height.div_ceil(2)];
    if stride > width || dst.len() > height * stride * 3 {
        dst.fill(0);
    }
    let rows = height.min(dst.len() / (stride * 3));
    let mut mcu = 0;
    for top in (0..height).step_by(16) {
        for left in (0..width).step_by(16) {
            if restart != 0 && mcu != 0 && mcu % restart == 0 {
                if bits.left >= 8 {
                    return None;
                }
                bits.word = 0;
                bits.left = 0;
                bits.data = bits
                    .data
                    .strip_prefix(&[0xff, 0xd0 + ((mcu / restart - 1) % 8) as u8])?;
                for c in &mut components {
                    c.predictor = 0;
                }
            }
            mcu += 1;
            for k in 0..4 {
                let block = components[0].block(&mut bits)?;
                let x = left + k % 2 * 8;
                let y = top + k / 2 * 8;
                let cols = width.min(stride).saturating_sub(x).min(8);
                if cols == 0 {
                    continue;
                }
                for j in 0..rows.saturating_sub(y).min(8) {
                    let start = 3 * ((y + j) * stride + x);
                    for (pixel, &luma) in dst[start..start + 3 * cols]
                        .chunks_exact_mut(3)
                        .zip(&block[j * 8..])
                    {
                        pixel[0] = luma;
                    }
                }
            }
            let cb = components[1].block(&mut bits)?;
            let cr = components[2].block(&mut bits)?;
            for j in 0..(height - top).div_ceil(2).min(8) {
                for i in 0..(width - left).div_ceil(2).min(8) {
                    uv[(top / 2 + j) * cw + left / 2 + i] = [cb[j * 8 + i], cr[j * 8 + i]];
                }
            }
        }
    }
    if bits.left >= 8 || !bits.data.starts_with(&[0xff, 0xd9]) {
        return None;
    }
    render(&uv, width, height, dst, stride);
    Some(())
}

fn render(uv: &[[u8; 2]], width: usize, height: usize, dst: &mut [u8], stride: usize) {
    let cw = width.div_ceil(2);
    // Keep the unrounded vertical sums and replicate the edge samples.
    let mut sums = vec![[0u16; 2]; cw + 2];
    let mut chroma = vec![[0u16; 2]; cw * 2];
    for (y, line) in dst.chunks_exact_mut(stride * 3).take(height).enumerate() {
        let cy = y / 2;
        let ny = if y % 2 == 0 {
            cy.saturating_sub(1)
        } else {
            (cy + 1).min((height - 1) / 2)
        };
        let near = &uv[cy * cw..][..cw];
        let far = &uv[ny * cw..][..cw];
        let line = &mut line[..width.min(stride) * 3];
        // libjpeg uses box expansion for at most two chroma columns.
        if cw <= 2 {
            for (x, pixel) in line.chunks_exact_mut(3).enumerate() {
                convert(pixel, near[x / 2].map(u16::from));
            }
            continue;
        }
        for ((sum, a), b) in sums[1..].iter_mut().zip(near).zip(far) {
            for c in 0..2 {
                sum[c] = 3 * u16::from(a[c]) + u16::from(b[c]);
            }
        }
        sums[0] = sums[1];
        sums[cw + 1] = sums[cw];
        // h2v2_fancy_upsample alternates the horizontal rounding bias.
        for (pair, w) in chroma.chunks_exact_mut(2).zip(sums.windows(3)) {
            for c in 0..2 {
                let mid = 3 * w[1][c];
                pair[0][c] = (mid + w[0][c] + 8) >> 4;
                pair[1][c] = (mid + w[2][c] + 7) >> 4;
            }
        }
        for (pixel, &uv) in line.chunks_exact_mut(3).zip(&chroma) {
            convert(pixel, uv);
        }
    }
}

#[inline]
fn convert(rgb: &mut [u8], [cb, cr]: [u16; 2]) {
    let luma = i32::from(rgb[0]);
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    // libjpeg's fixed-point full-range BT.601 conversion.
    let channel = |delta: i32| (luma + ((delta + 32768) >> 16)).clamp(0, 255) as u8;
    rgb.copy_from_slice(&[
        channel(91881 * cr),
        channel(-22554 * cb - 46802 * cr),
        channel(116130 * cb),
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_dimensions_must_match() {
        let src = include_bytes!("../tests/data/2995/53x37.jpg");
        assert!(scan(src, 53, 37).is_some());
        assert!(scan(src, 52, 37).is_none());
        assert!(scan(src, 53, 38).is_none());
    }

    #[test]
    fn ac_run_at_last_coefficient() {
        // DC zero (0), three ZRLs (00 each), then 01/+1 and 10/+1.
        // After the ZRLs k=49. A run of 12 leaves k=62 for 0x11,
        // which writes index 63. A run of 13 pushes that write to 64.
        for (first, valid) in [(0xc1, true), (0xd1, false)] {
            let symbols = [0xf0, first, 0x11];
            let mut component = Component {
                quant: &[1; 64],
                dc: Rc::new(Huffman::new(&[1], &[0]).unwrap()),
                ac: Rc::new(Huffman::new(&[0, 3], &symbols).unwrap()),
                predictor: 0,
            };
            let mut bits = Bits {
                data: &[0, 0xe8],
                word: 0,
                left: 0,
            };
            assert_eq!(component.block(&mut bits).is_some(), valid);
        }
    }
}
