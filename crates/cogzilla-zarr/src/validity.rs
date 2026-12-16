//! CF missingness in packed sample units, before unpacking or projection to a real value.

use crate::select::{ExactValidBound, exact_valid_min_max};
use crate::{ArrayMeta, SampleType, StorageFillValue, ZarrVersion};
use cogzilla_raster::{ScalarValue, exact_i64_from_f64};

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Scalar<T> {
    pub missing: Vec<T>,
    pub range: Option<(T, T)>,
}

impl<T: Copy + PartialOrd> Scalar<T> {
    #[inline]
    pub(crate) fn accepts(&self, v: T) -> bool {
        let in_range = match self.range {
            Some((lo, hi)) => lo <= v && v <= hi,
            None => v.partial_cmp(&v).is_some(), // excludes floating-point NaN
        };
        in_range && !matches_sentinel(&self.missing, v)
    }
}

#[inline]
fn matches_sentinel<T: PartialEq>(missing: &[T], v: T) -> bool {
    match missing {
        [] => false,
        [one] => v == *one,
        many => many.contains(&v),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Complex<T>(Vec<(T, T)>);

impl<T: Copy + PartialEq + Into<f64>> Complex<T> {
    #[inline]
    pub(crate) fn accepts(&self, (re, im): (T, T)) -> bool {
        re.into().is_finite() && im.into().is_finite() && !matches_sentinel(&self.0, (re, im))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PackedValidity {
    U8(Scalar<u8>),
    I8(Scalar<i8>),
    U16(Scalar<u16>),
    I16(Scalar<i16>),
    U32(Scalar<u32>),
    I32(Scalar<i32>),
    U64(Scalar<u64>),
    I64(Scalar<i64>),
    F16(Scalar<f32>),
    F32(Scalar<f32>),
    F64(Scalar<f64>),
    CInt16(Complex<f32>),
    CInt32(Complex<f64>),
    CFloat32(Complex<f32>),
    CFloat64(Complex<f64>),
}

type Bounds = (Option<ExactValidBound>, Option<ExactValidBound>);

fn integer<T: Copy + TryFrom<i128> + Into<i128>>(
    missing: Vec<T>,
    bounds: Bounds,
    min: T,
    max: T,
) -> Scalar<T> {
    let bound = |b, lower| match b {
        ExactValidBound::Int(i) => i,
        ExactValidBound::Float(f) if lower => f.ceil() as i128,
        ExactValidBound::Float(f) => f.floor() as i128,
    };
    let range = (bounds != (None, None)).then(|| {
        let lo = bounds
            .0
            .map_or(min.into(), |b| bound(b, true))
            .max(min.into());
        let hi = bounds
            .1
            .map_or(max.into(), |b| bound(b, false))
            .min(max.into());
        // Intersect with the dtype domain. A disjoint interval rejects every sample.
        match (T::try_from(lo), T::try_from(hi)) {
            (Ok(lo), Ok(hi)) => (lo, hi),
            _ => (max, min),
        }
    });
    Scalar { missing, range }
}

fn converted<T: PartialEq>(values: &[f64], convert: impl Fn(f64) -> Option<T>) -> Vec<T> {
    let mut out = Vec::new();
    for value in values.iter().copied().filter_map(convert) {
        if !out.contains(&value) {
            out.push(value);
        }
    }
    out
}

fn floating<T: Copy + PartialEq + Into<f64>>(
    values: &[f64],
    bounds: Bounds,
    pack: impl Fn(f64) -> T,
) -> Scalar<T> {
    let missing = converted(values, |v| {
        let q = pack(v);
        (!v.is_nan() && (!v.is_finite() || q.into().is_finite())).then_some(q)
    });
    let range = (bounds != (None, None)).then(|| {
        (
            pack(bounds.0.map_or(f64::NEG_INFINITY, ExactValidBound::as_f64)),
            pack(bounds.1.map_or(f64::INFINITY, ExactValidBound::as_f64)),
        )
    });
    Scalar { missing, range }
}

fn complex<T: Copy>(
    meta: &ArrayMeta,
    nodata_override: Option<f64>,
    pack: impl Fn(f64) -> Option<T>,
) -> Complex<T> {
    let mut pairs = meta.complex_nodata_values();
    // A request override matches both (v, 0) and (v, v). CF metadata contributes pairs only.
    if let Some(v) = nodata_override {
        pairs.extend([(v, 0.0), (v, v)]);
    }
    Complex(
        pairs
            .into_iter()
            // Complex::accepts already excludes non-finite samples. Omit
            // unmatchable NaN pairs so identical validity rules compare equal.
            .filter(|(re, im)| re.is_finite() && im.is_finite())
            .filter_map(|(re, im)| Some((pack(re)?, pack(im)?)))
            .collect(),
    )
}

/// Decode JSON integers directly so adjacent i64/u64 sentinels never alias through f64.
fn wide_sentinels<T: Copy + PartialEq>(
    meta: &ArrayMeta,
    storage_fill: Option<T>,
    extract: impl Fn(&StorageFillValue) -> Option<T>,
    request_fill: Option<T>,
) -> Vec<T> {
    let decode = |v: &serde_json::Value| {
        crate::decode_storage_fill_value(v, meta.dtype, meta.endianness, meta.cf_unsigned)
            .ok()
            .flatten()
            .as_ref()
            .and_then(&extract)
    };
    let mut missing = Vec::new();
    let mut add = |value| {
        if !missing.contains(&value) {
            missing.push(value);
        }
    };
    let fill = match meta.attributes.get("_FillValue").filter(|v| !v.is_null()) {
        Some(v) => decode(v),
        None if meta.version == ZarrVersion::V2 => storage_fill,
        None => None,
    };
    if let Some(v) = fill {
        add(v);
    }
    if let Some(v) = meta.attributes.get("missing_value") {
        let list = v
            .as_array()
            .map_or_else(|| std::slice::from_ref(v), Vec::as_slice);
        list.iter().filter_map(decode).for_each(&mut add);
    }
    if let Some(v) = request_fill {
        add(v);
    }
    missing
}

impl PackedValidity {
    pub(crate) fn from_meta(meta: &ArrayMeta, nodata_override: Option<f64>) -> Self {
        Self::from_meta_scalar(meta, nodata_override.map(ScalarValue::F64))
    }

    pub(crate) fn from_meta_scalar(
        meta: &ArrayMeta,
        nodata_override: Option<ScalarValue>,
    ) -> Self {
        use SampleType::*;
        let nodata_f64 = nodata_override.map(ScalarValue::as_f64);
        let needs_scalar = !matches!(meta.dtype, Int64 | Uint64);
        let mut values = if needs_scalar {
            meta.nodata_values()
        } else {
            Vec::new()
        };
        if needs_scalar && let Some(v) = nodata_f64 {
            crate::push_unique_f64(&mut values, v);
        }
        let bounds = exact_valid_min_max(meta);
        macro_rules! small_int {
            ($ty:ty) => {{
                let missing = converted(&values, |v| {
                    cogzilla_raster::exact_i64_from_f64(v).and_then(|i| <$ty>::try_from(i).ok())
                });
                integer(missing, bounds, <$ty>::MIN, <$ty>::MAX)
            }};
        }
        match meta.dtype {
            Uint8 | Bool => Self::U8(small_int!(u8)),
            Int8 => Self::I8(small_int!(i8)),
            Uint16 => Self::U16(small_int!(u16)),
            Int16 => Self::I16(small_int!(i16)),
            Uint32 => Self::U32(small_int!(u32)),
            Int32 => Self::I32(small_int!(i32)),
            Int64 => {
                let missing = wide_sentinels(
                    meta,
                    meta.storage_fill_i64(),
                    StorageFillValue::as_i64,
                    nodata_override.and_then(ScalarValue::exact_i64),
                );
                Self::I64(integer(missing, bounds, i64::MIN, i64::MAX))
            }
            Uint64 => {
                let missing = wide_sentinels(
                    meta,
                    meta.storage_fill_u64(),
                    StorageFillValue::as_u64,
                    nodata_override.and_then(ScalarValue::exact_u64),
                );
                Self::U64(integer(missing, bounds, u64::MIN, u64::MAX))
            }
            Float16 => Self::F16(floating(&values, bounds, |v| crate::packed_f16(v).to_f32())),
            Float32 => Self::F32(floating(&values, bounds, |v| v as f32)),
            Float64 => Self::F64(floating(&values, bounds, |v| v)),
            CInt16 => Self::CInt16(complex(meta, nodata_f64, |v| {
                exact_i64_from_f64(v)
                    .and_then(|n| i16::try_from(n).ok())
                    .map(f32::from)
            })),
            CInt32 => Self::CInt32(complex(meta, nodata_f64, |v| {
                exact_i64_from_f64(v)
                    .and_then(|n| i32::try_from(n).ok())
                    .map(f64::from)
            })),
            CFloat32 => Self::CFloat32(complex(meta, nodata_f64, |v| Some(v as f32))),
            CFloat64 => Self::CFloat64(complex(meta, nodata_f64, Some)),
            Uint1 | Uint4 | Uint12 => unreachable!("bit-packed TIFF dtypes cannot occur in Zarr"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_meta(data_type: &str) -> ArrayMeta {
        let json = format!(
            r#"{{"zarr_format":3,"node_type":"array","shape":[2,2],"data_type":"{data_type}","chunk_grid":{{"name":"regular","configuration":{{"chunk_shape":[2,2]}}}},"chunk_key_encoding":{{"name":"default","configuration":{{"separator":"/"}}}},"fill_value":0,"codecs":[{{"name":"bytes","configuration":{{"endian":"little"}}}}],"dimension_names":["y","x"],"attributes":{{}}}}"#
        );
        ArrayMeta::from_v3(json.as_bytes()).expect("valid v3 meta")
    }

    #[test]
    fn packed_validity_scalar_preserves_odd_64bit_integers_and_u64_max_3321() {
        let odd_i64 = (1_i64 << 53) + 1;
        let even_i64 = 1_i64 << 53;
        let meta_i64 = test_meta("int64");
        match PackedValidity::from_meta_scalar(&meta_i64, Some(ScalarValue::I64(odd_i64))) {
            PackedValidity::I64(rule) => {
                assert!(!rule.accepts(odd_i64), "exact i64 sentinel must be masked");
                assert!(
                    rule.accepts(even_i64),
                    "adjacent i64 neighbor must stay valid"
                );
            }
            other => panic!("expected I64 validity, got {other:?}"),
        }

        let meta_u64 = test_meta("uint64");
        match PackedValidity::from_meta_scalar(&meta_u64, Some(ScalarValue::U64(u64::MAX))) {
            PackedValidity::U64(rule) => {
                assert!(!rule.accepts(u64::MAX), "u64::MAX sentinel must be masked");
                assert!(
                    rule.accepts(u64::MAX - 1),
                    "u64::MAX - 1 neighbor must stay valid"
                );
            }
            other => panic!("expected U64 validity, got {other:?}"),
        }
    }
}
