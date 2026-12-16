//! Compile the output layout and sentinel once. The same normalized specification
//! is used for strips, tile padding, every image IFD and every overview reduction.

use super::{GeoTiffPhotometric, GeoTiffSample, GeoTiffSpec, geotiff_sample};
use cogzilla_raster::{NodataSentinel, SampleType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MaskPlacement {
    NoMask,
    InternalIfd,
    AlphaBand,
}

impl MaskPlacement {
    fn for_data(mask: bool, bands: u16, alpha_eligible: bool) -> Self {
        // GDAL recognizes alpha as dataset validity only for gray+alpha and RGB+alpha.
        if !mask {
            Self::NoMask
        } else if alpha_eligible && matches!(bands, 1 | 3) {
            Self::AlphaBand
        } else {
            Self::InternalIfd
        }
    }

    pub(super) fn is_alpha_sample(self, band: usize, out_bands: usize) -> bool {
        self == Self::AlphaBand && band + 1 == out_bands
    }
}

#[derive(Debug, Clone, Copy)]
enum Sentinel {
    Integer(NodataSentinel<i128>),
    Float(NodataSentinel<f64>),
}

impl GeoTiffSample {
    fn integer_range(self) -> (i128, i128) {
        let bits = self.bits();
        match self.format() {
            1 => (0, (1_i128 << bits) - 1),
            2 => (-(1_i128 << (bits - 1)), (1_i128 << (bits - 1)) - 1),
            _ => unreachable!("integer range on a floating-point sample"),
        }
    }
}

impl Sentinel {
    fn numeric(sample: GeoTiffSample, value: f64) -> Option<Self> {
        if sample.is_float() {
            let stored = if sample == GeoTiffSample::F32 {
                f64::from(value as f32)
            } else {
                value
            };
            return (!stored.is_infinite()).then_some(Self::Float(NodataSentinel(stored)));
        }
        (value.fract() == 0.0)
            .then_some(value as i128)
            .and_then(|v| Self::integer(sample, v))
    }

    fn integer(sample: GeoTiffSample, value: i128) -> Option<Self> {
        let (min, max) = sample.integer_range();
        (min..=max)
            .contains(&value)
            .then_some(Self::Integer(NodataSentinel(value)))
    }

    fn from_scalar(sample: GeoTiffSample, value: cogzilla_raster::ScalarValue) -> Option<Self> {
        match value {
            cogzilla_raster::ScalarValue::I64(v) if !sample.is_float() => {
                Self::integer(sample, i128::from(v))
            }
            cogzilla_raster::ScalarValue::U64(v) if !sample.is_float() => {
                Self::integer(sample, i128::from(v))
            }
            other => Self::numeric(sample, other.as_f64()),
        }
    }

    fn parse(sample: GeoTiffSample, text: &str) -> Option<Self> {
        let text = text.trim();
        // Preserve the low bits of exact i64/u64 strings, even above 2^53.
        if !sample.is_float()
            && let Ok(v) = text.parse::<i128>()
        {
            return Self::integer(sample, v);
        }
        Self::numeric(sample, text.parse().ok()?)
    }
}

/// Typed writers keep a storable replacement for missing samples even when an
/// independent mask makes the GDAL_NODATA tag unnecessary.
#[derive(Debug)]
pub(super) struct OutputEncoding<T> {
    sample: GeoTiffSample,
    pub(super) placement: MaskPlacement,
    pub(super) out_bands: u16,
    photometric: GeoTiffPhotometric,
    extra: Vec<u16>,
    pub(super) fill: Option<T>,
    tag: Option<String>,
    sentinel: Option<Sentinel>,
}

impl OutputEncoding<f64> {
    pub(super) fn typed(bands: u16, kind: SampleType, mask: bool, nodata: Option<f64>) -> Self {
        Self::typed_scalar(
            bands,
            kind,
            mask,
            nodata.map(cogzilla_raster::ScalarValue::F64),
        )
    }

    pub(super) fn typed_scalar(
        bands: u16,
        kind: SampleType,
        mask: bool,
        nodata: Option<cogzilla_raster::ScalarValue>,
    ) -> Self {
        let sample = geotiff_sample(kind);
        let sentinel = nodata
            .filter(|v| match kind {
                SampleType::Uint1 | SampleType::Uint4 | SampleType::Uint12 => {
                    kind.storable_range().is_none_or(|(lo, hi)| {
                        let f = v.as_f64();
                        f.is_finite() && f >= lo && f <= hi
                    })
                }
                _ => true,
            })
            .and_then(|v| Sentinel::from_scalar(sample, v));
        let fill = nodata.filter(|_| sentinel.is_some()).map(|v| v.as_f64());
        let tag = if mask {
            None
        } else {
            sentinel.map(|v| match v {
                Sentinel::Integer(v) => v.value().to_string(),
                Sentinel::Float(v) if v.value().is_nan() => "nan".to_owned(),
                Sentinel::Float(v) if sample == GeoTiffSample::F32 => {
                    (v.into_inner() as f32).to_string()
                }
                Sentinel::Float(v) => v.value().to_string(),
            })
        };
        let placement = MaskPlacement::for_data(
            mask,
            bands,
            matches!(kind, SampleType::Uint8 | SampleType::Uint16),
        );
        Self::new(bands, sample, placement, fill, tag, sentinel)
    }
}

impl OutputEncoding<()> {
    pub(super) fn npy(bands: u16, sample: GeoTiffSample, mask: bool, nodata: Option<&str>) -> Self {
        let sentinel = nodata.and_then(|v| Sentinel::parse(sample, v));
        let tag = nodata
            .filter(|_| sentinel.is_some() && !mask)
            .map(str::to_owned);
        let placement =
            MaskPlacement::for_data(mask, bands, !super::uses_internal_mask_ifd(sample));
        Self::new(bands, sample, placement, None, tag, sentinel)
    }
}

impl<T> OutputEncoding<T> {
    fn new(
        bands: u16,
        sample: GeoTiffSample,
        placement: MaskPlacement,
        fill: Option<T>,
        tag: Option<String>,
        sentinel: Option<Sentinel>,
    ) -> Self {
        let rgb =
            bands == 3 && (sample == GeoTiffSample::U8 || placement == MaskPlacement::AlphaBand);
        let photometric = if rgb {
            GeoTiffPhotometric::Rgb
        } else {
            GeoTiffPhotometric::MinIsBlack
        };
        let mut extra = vec![0; usize::from(bands.saturating_sub(if rgb { 3 } else { 1 }))];
        let mut out_bands = bands;
        if placement == MaskPlacement::AlphaBand {
            extra.push(2);
            out_bands += 1;
        }
        Self {
            sample,
            placement,
            out_bands,
            photometric,
            extra,
            fill,
            tag,
            sentinel,
        }
    }

    pub(super) fn plan(
        &self,
        width: u32,
        height: u32,
        layout: super::GeoTiffLayout,
        bbox: [f64; 4],
        epsg: u16,
    ) -> TiffValidityPlan<'_> {
        let spec = GeoTiffSpec {
            width,
            height,
            bands: self.out_bands,
            sample: self.sample,
            sample_format_tag: true,
            layout,
            photometric: self.photometric,
            extra_samples: &self.extra,
            nodata: self.tag.as_deref(),
            bbox,
            epsg,
        };
        TiffValidityPlan::compile(spec, self.sentinel.filter(|_| self.tag.is_some()))
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TiffValidityPlan<'a> {
    pub(super) spec: GeoTiffSpec<'a>,
    pub(super) tags: super::RewriteTags<'a>,
    pub(super) alpha_band: Option<usize>,
    pub(super) int_nodata: Option<i128>,
    pub(super) float_nodata: Option<f64>,
    replacement: Option<i128>,
    float_replacement: Option<f64>,
}

impl<'a> TiffValidityPlan<'a> {
    /// Low-level callers supply an existing layout, including any explicit alpha.
    pub(super) fn declared(spec: &GeoTiffSpec<'a>) -> Self {
        let sentinel = spec
            .nodata
            .and_then(|text| Sentinel::parse(spec.sample, text));
        Self::compile(*spec, sentinel)
    }

    fn compile(mut spec: GeoTiffSpec<'a>, sentinel: Option<Sentinel>) -> Self {
        let alpha_band = super::alpha_band_index(&spec);
        let (int_nodata, float_nodata) = match sentinel {
            Some(Sentinel::Integer(v)) => (Some(v.into_inner()), None),
            Some(Sentinel::Float(v)) => (None, Some(v.into_inner())),
            None => {
                spec.nodata = None;
                (None, None)
            }
        };
        // A declared sentinel applies to data bands even when alpha is also present.
        let replacement = int_nodata.map(|v| {
            // i128 holds every TIFF integer and its immediate neighbours.
            let (_, max) = spec.sample.integer_range();
            if v < max { v + 1 } else { v - 1 }
        });
        let float_replacement = float_nodata.filter(|v| v.is_finite()).map(|v| {
            if spec.sample == GeoTiffSample::F32 {
                let f = v as f32;
                let nudged = if f < f32::MAX {
                    f.next_up()
                } else {
                    f.next_down()
                };
                f64::from(nudged)
            } else if v < f64::MAX {
                v.next_up()
            } else {
                v.next_down()
            }
        });
        Self {
            spec,
            tags: Default::default(),
            alpha_band,
            int_nodata,
            float_nodata,
            replacement,
            float_replacement,
        }
    }

    #[inline]
    pub(super) fn integer_output(&self, mean: Option<i128>) -> i128 {
        match mean {
            None => self.int_nodata.unwrap_or(0),
            Some(v) if Some(v) == self.int_nodata => self.replacement.unwrap_or(v),
            Some(v) => v,
        }
    }

    #[inline]
    pub(super) fn float_output(&self, mean: f64) -> f64 {
        let Some(nd) = self.float_nodata else {
            return mean;
        };
        let collides = if self.spec.sample == GeoTiffSample::F32 {
            (mean as f32) == (nd as f32)
        } else {
            mean == nd
        };
        if collides {
            self.float_replacement.unwrap_or(mean)
        } else {
            mean
        }
    }

    pub(super) fn pad_sample(&self) -> [u8; 8] {
        if let Some(v) = self.float_nodata {
            if self.spec.sample == GeoTiffSample::F64 {
                return v.to_le_bytes();
            }
            let mut out = [0; 8];
            out[..4].copy_from_slice(&(v as f32).to_le_bytes());
            out
        } else {
            (self.int_nodata.unwrap_or(0) as u64).to_le_bytes()
        }
    }
}

/// Preserve per-band holes across lossy casts and successive reductions. Allocate
/// only at the first hole. Dataset masks stay separate and never need expanding.
#[derive(Debug, Default)]
pub(super) struct OverviewValidity {
    bits: Vec<u8>,
}

impl OverviewValidity {
    pub(super) fn collect(
        grid: (u32, u32),
        options: super::GeoTiffWriteOptions,
        bands: usize,
        valid: impl Fn(usize, usize) -> bool,
    ) -> Self {
        let mut mask = Self::default();
        let (w, h) = grid;
        if options.overviews && options.tile_size.is_some_and(|ts| w.max(h) > ts) {
            let Some(pixels) = (w as usize).checked_mul(h as usize) else {
                return mask;
            };
            for b in 0..bands {
                for i in 0..pixels {
                    if !valid(b, i) {
                        mask.invalidate(bands, pixels, b, i);
                    }
                }
            }
        }
        mask
    }

    pub(super) fn invalidate(&mut self, bands: usize, pixels: usize, b: usize, i: usize) {
        let stride = pixels.div_ceil(8);
        let Some(total) = bands.checked_mul(stride) else {
            return;
        };
        if self.bits.is_empty() {
            self.bits.resize(total, 0xff);
        }
        if let Some(slot) = b
            .checked_mul(stride)
            .and_then(|off| off.checked_add(i / 8))
            .and_then(|idx| self.bits.get_mut(idx))
        {
            *slot &= !(1 << (i % 8));
        }
    }

    pub(super) fn view<'a>(
        &'a self,
        bands: usize,
        pixels: usize,
        mask: Option<&'a [u8]>,
    ) -> cogzilla_raster::SampleValidity<'a> {
        use cogzilla_raster::{BandMasksRef, Opacity, SampleValidity, Validity};
        let valid = if self.bits.is_empty() {
            Validity::AllValid
        } else {
            let Some(bits) = BandMasksRef::new(&self.bits, bands, pixels) else {
                unreachable!("overview mask was allocated with these dimensions")
            };
            Validity::PerBand(bits)
        };
        SampleValidity {
            valid,
            opacity: mask.map_or(Opacity::Opaque, Opacity::U8),
        }
    }
}
