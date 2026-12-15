//! Shared 24-bit elevation encodings. Masking is handled by the caller.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainRounding {
    /// NumPy's `around`: an exact half-step selects the even code.
    TiesToEven,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainOverflow {
    Clamp,
}

/// Terrain-RGB quantization. Private fields keep the offset and scale valid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainRgbSpec {
    baseval: f64,
    interval: f64,
    pub rounding: TerrainRounding,
    pub overflow: TerrainOverflow,
}

// Construction excludes NaN in both floating-point fields.
impl Eq for TerrainRgbSpec {}

impl Default for TerrainRgbSpec {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl TerrainRgbSpec {
    pub const DEFAULT: Self = Self {
        baseval: -10_000.0,
        interval: 0.1,
        rounding: TerrainRounding::TiesToEven,
        overflow: TerrainOverflow::Clamp,
    };

    pub fn new(baseval: f64, interval: f64) -> Result<Self, &'static str> {
        if !baseval.is_finite() {
            return Err("terrainrgb baseval must be finite");
        }
        if !interval.is_finite() || interval <= 0.0 {
            return Err("terrainrgb interval must be finite and greater than 0");
        }
        Ok(Self {
            baseval,
            interval,
            ..Self::DEFAULT
        })
    }

    pub const fn baseval(self) -> f64 {
        self.baseval
    }
    pub const fn interval(self) -> f64 {
        self.interval
    }

    /// Unclipped code for callers checking the dynamic range of an entire plane.
    #[inline]
    pub fn quantize(self, elevation: f64) -> f64 {
        match self.rounding {
            TerrainRounding::TiesToEven => {
                ((elevation - self.baseval) / self.interval).round_ties_even()
            }
        }
    }

    #[inline]
    pub fn encode_pixel(self, elevation: f64) -> [u8; 3] {
        let code = match self.overflow {
            TerrainOverflow::Clamp => self.quantize(elevation).clamp(0.0, 16_777_215.0),
        };
        rgb(code as u32)
    }
}

/// Mapzen Terrarium as implemented by TiTiler, clipped before extracting the fraction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TerrariumSpec;

impl TerrariumSpec {
    pub const DEFAULT: Self = Self;

    #[inline]
    pub fn encode_pixel(self, elevation: f64) -> [u8; 3] {
        rgb(((elevation + 32768.0).clamp(0.0, 65535.0) * 256.0) as u32)
    }
}

#[inline]
fn rgb(code: u32) -> [u8; 3] {
    let [_, r, g, b] = code.to_be_bytes();
    [r, g, b]
}
