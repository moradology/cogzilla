//! Interleaved baseline YCbCr 4:2:0 only (#2995). zune-jpeg 0.4.21
//! reverses the last horizontal weights and rounds between filter passes.
//! Its public YCbCr output is already upsampled, and its 12-bit IDCT
//! constants can leave two RGB levels of error even with correct filtering.
//! Keep zune for header validation and as fallback for other streams.

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

// First four rows of the 8-point cosine transform, expanded from
// libjpeg ISLOW's 13-bit rounded butterfly factors. The other four
// mirror these with the odd frequencies negated.
fn transform([a, b, c, d, e, f, g, h]: [i64; 8], shift: u32) -> [i64; 8] {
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

fn idct(mut block: [i64; 64]) -> [u8; 64] {
    // Retain two fractional bits between column and row transforms.
    for x in 0..8 {
        let col = transform(std::array::from_fn(|y| block[y * 8 + x]), 11);
        for y in 0..8 {
            block[y * 8 + x] = col[y];
        }
    }
    let mut pixels = [0; 64];
    for (src, dst) in block.chunks_exact(8).zip(pixels.chunks_exact_mut(8)) {
        let row = transform(std::array::from_fn(|x| src[x]), 18);
        dst.copy_from_slice(&row.map(|v| (v + 128).clamp(0, 255) as u8));
    }
    pixels
}

struct Bits<'a> {
    data: &'a [u8],
    byte: u8,
    left: u8,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<usize> {
        if self.left == 0 {
            self.byte = *self.data.split_off_first()?;
            if self.byte == 0xff && *self.data.split_off_first()? != 0 {
                return None;
            }
            self.left = 8;
        }
        self.left -= 1;
        Some(usize::from((self.byte >> self.left) & 1))
    }

    fn signed(&mut self, size: u8) -> Option<i64> {
        if size == 0 {
            return Some(0);
        }
        if size > 11 {
            return None;
        }
        let mut n = 0;
        for _ in 0..size {
            n = 2 * n + self.bit()? as i64;
        }
        if n < 1 << (size - 1) {
            n -= (1 << size) - 1;
        }
        Some(n)
    }
}

#[derive(Default, Clone, Copy)]
struct Huffman<'a> {
    counts: &'a [u8],
    symbols: &'a [u8],
}

impl Huffman<'_> {
    fn read(&self, bits: &mut Bits<'_>) -> Option<u8> {
        // Index relative to the first canonical code at each length.
        let mut index = 0;
        let mut base = 0;
        for &count in self.counts {
            index = index * 2 + bits.bit()?;
            if index < count as usize {
                return self.symbols.get(base + index).copied();
            }
            index -= count as usize;
            base += count as usize;
        }
        None
    }
}

struct Component<'a> {
    quant: &'a [u8],
    dc: Huffman<'a>,
    ac: Huffman<'a>,
    predictor: i64,
}

impl Component<'_> {
    fn block(&mut self, bits: &mut Bits<'_>) -> Option<[u8; 64]> {
        let category = self.dc.read(bits)?;
        self.predictor += bits.signed(category)?;
        // Bound the accumulated DC term before dequantization, even on
        // corrupt input. An 8-bit block averages between -128 and 127.
        if !(-1024..=1024).contains(&self.predictor) {
            return None;
        }
        let mut coeff = [0; 64];
        coeff[0] = self.predictor * i64::from(*self.quant.first()?);
        let mut k = 1;
        while k < 64 {
            let rs = self.ac.read(bits)?;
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
            coeff[*ZIGZAG.get(k)?] = bits.signed(size)? * i64::from(self.quant[k]);
            k += 1;
        }
        Some(idct(coeff))
    }
}

fn scan(mut src: &[u8]) -> Option<([Component<'_>; 3], Bits<'_>, usize)> {
    src = src.strip_prefix(&[0xff, 0xd8])?;
    let mut quant = [None; 4];
    let mut dc = [Huffman::default(); 4];
    let mut ac = dc;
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
                    *tables.get_mut((id & 15) as usize)? = Huffman {
                        counts,
                        symbols: body.split_off(..n)?,
                    };
                }
            }
            0xdd => restart = usize::from(u16::from_be_bytes(body.try_into().ok()?)),
            0xda if matches!(body, [3, 1, _, 2, _, 3, _, 0, 63, 0]) => {
                let component = |i: usize| {
                    let selector = body[2 + i * 2];
                    Some(Component {
                        quant: (*quant.get(frame?[8 + i * 3] as usize)?)?,
                        dc: *dc.get((selector >> 4) as usize)?,
                        ac: *ac.get((selector & 15) as usize)?,
                        predictor: 0,
                    })
                };
                return Some((
                    [component(0)?, component(1)?, component(2)?],
                    Bits {
                        data: src,
                        byte: 0,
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
    let (mut components, mut bits, restart) = scan(src)?;
    // Store luma directly in the destination's R slots. Keep both chroma
    // planes at native resolution so the filter crosses MCU boundaries.
    let cw = width.div_ceil(2);
    let mut uv = vec![[0; 2]; cw * height.div_ceil(2)];
    dst.fill(0);
    let rows = height.min(dst.len() / (stride * 3));
    let mut mcu = 0;
    for top in (0..height).step_by(16) {
        for left in (0..width).step_by(16) {
            if restart != 0 && mcu != 0 && mcu % restart == 0 {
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
                for j in 0..rows.saturating_sub(y).min(8) {
                    for i in 0..width.min(stride).saturating_sub(x).min(8) {
                        dst[3 * ((y + j) * stride + x + i)] = block[j * 8 + i];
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
    if !bits.data.starts_with(&[0xff, 0xd9]) {
        return None;
    }
    render(&uv, width, height, dst, stride);
    Some(())
}

fn render(uv: &[[u8; 2]], width: usize, height: usize, dst: &mut [u8], stride: usize) {
    let cw = width.div_ceil(2);
    for (y, line) in dst.chunks_exact_mut(stride * 3).take(height).enumerate() {
        let cy = y / 2;
        let ny = if y % 2 == 0 {
            cy.saturating_sub(1)
        } else {
            (cy + 1).min((height - 1) / 2)
        };
        for (x, rgb) in line.chunks_exact_mut(3).take(width).enumerate() {
            let luma = i32::from(rgb[0]);
            let cx = x / 2;
            let nx = if x % 2 == 0 {
                cx.saturating_sub(1)
            } else {
                (cx + 1).min((width - 1) / 2)
            };
            let chroma = |channel: usize| {
                let sample = |i: usize, j: usize| i32::from(uv[j * cw + i][channel]);
                // libjpeg h2v2_fancy_upsample alternates rounding bias.
                // libjpeg uses box expansion for at most two chroma columns.
                let value = if cw <= 2 {
                    sample(cx, cy)
                } else {
                    let vertical = |i| 3 * sample(i, cy) + sample(i, ny);
                    (3 * vertical(cx) + vertical(nx) + if x % 2 == 0 { 8 } else { 7 }) >> 4
                };
                value - 128
            };
            let cb = chroma(0);
            let cr = chroma(1);
            // libjpeg's fixed-point full-range BT.601 conversion.
            let channel = |delta: i32| (luma + ((delta + 32768) >> 16)).clamp(0, 255) as u8;
            rgb.copy_from_slice(&[
                channel(91881 * cr),
                channel(-22554 * cb - 46802 * cr),
                channel(116130 * cb),
            ]);
        }
    }
}
