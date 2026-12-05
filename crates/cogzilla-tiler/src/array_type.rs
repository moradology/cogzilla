//! The type an array of data is written in, as TiTiler writes it: the raster's own type,
//! the type that holds every band when several are stacked, and what numexpr makes of band
//! math. The renderers work in single precision; an array they write is rewritten in this
//! type before it is answered.

use cogzilla_kernel::pixel_selection::Selection;
use cogzilla_raster::SampleType;

/// Associative, commutative, idempotent sample-type promotion accumulator (SM-1).
///
/// Accumulates original [`SampleType`] inputs in a bitset so multi-band and multi-scene dtype
/// resolution is strictly order- and partition-independent. Unlike a pairwise fold of
/// [`wider_type`], merging `[Uint16, Int16]` and then `Float32` does not lose the fact that the
/// integer inputs were 16-bit and therefore still fit losslessly in `Float32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DtypeRule {
    mask: u32,
}

impl DtypeRule {
    const ALL_TYPES: [SampleType; 19] = [
        SampleType::Bool,
        SampleType::Uint1,
        SampleType::Uint4,
        SampleType::Uint8,
        SampleType::Int8,
        SampleType::Uint12,
        SampleType::Uint16,
        SampleType::Int16,
        SampleType::Uint32,
        SampleType::Int32,
        SampleType::Uint64,
        SampleType::Int64,
        SampleType::Float16,
        SampleType::Float32,
        SampleType::Float64,
        SampleType::CInt16,
        SampleType::CInt32,
        SampleType::CFloat32,
        SampleType::CFloat64,
    ];

    const fn bit(st: SampleType) -> u32 {
        let idx: u32 = match st {
            SampleType::Bool => 0,
            SampleType::Uint1 => 1,
            SampleType::Uint4 => 2,
            SampleType::Uint8 => 3,
            SampleType::Int8 => 4,
            SampleType::Uint12 => 5,
            SampleType::Uint16 => 6,
            SampleType::Int16 => 7,
            SampleType::Uint32 => 8,
            SampleType::Int32 => 9,
            SampleType::Uint64 => 10,
            SampleType::Int64 => 11,
            SampleType::Float16 => 12,
            SampleType::Float32 => 13,
            SampleType::Float64 => 14,
            SampleType::CInt16 => 15,
            SampleType::CInt32 => 16,
            SampleType::CFloat32 => 17,
            SampleType::CFloat64 => 18,
        };
        1u32 << idx
    }

    const ANY_FLOAT_MASK: u32 = Self::bit(SampleType::Float16)
        | Self::bit(SampleType::Float32)
        | Self::bit(SampleType::Float64)
        | Self::bit(SampleType::CInt16)
        | Self::bit(SampleType::CInt32)
        | Self::bit(SampleType::CFloat32)
        | Self::bit(SampleType::CFloat64);

    const NARROW_FOR_F32_MASK: u32 = Self::bit(SampleType::Bool)
        | Self::bit(SampleType::Uint1)
        | Self::bit(SampleType::Uint4)
        | Self::bit(SampleType::Uint8)
        | Self::bit(SampleType::Int8)
        | Self::bit(SampleType::Uint12)
        | Self::bit(SampleType::Uint16)
        | Self::bit(SampleType::Int16)
        | Self::bit(SampleType::Float16)
        | Self::bit(SampleType::Float32)
        | Self::bit(SampleType::CInt16)
        | Self::bit(SampleType::CFloat32);

    /// Empty accumulator (no inputs observed yet).
    #[inline]
    pub const fn empty() -> Self {
        Self { mask: 0 }
    }

    /// Accumulator containing a single sample type.
    #[inline]
    pub const fn of(st: SampleType) -> Self {
        Self {
            mask: Self::bit(st),
        }
    }

    /// Returns `true` if no sample types have been accumulated.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.mask == 0
    }

    /// Returns `true` if at least one sample type has been accumulated and every accumulated
    /// type is an integer type (i.e. `SampleType::storable_range().is_some()`, excluding
    /// `Float16`, `Float32`, `Float64`, and complex types).
    #[inline]
    pub const fn is_all_integer(self) -> bool {
        self.mask != 0 && (self.mask & Self::ANY_FLOAT_MASK) == 0
    }

    /// Whether any original input requires f64 to preserve its samples.
    #[inline]
    pub(crate) const fn has_wide_input(self) -> bool {
        self.mask & !Self::NARROW_FOR_F32_MASK != 0
    }

    /// Record another sample type into this accumulator.
    #[inline]
    pub fn insert(&mut self, st: SampleType) {
        self.mask |= Self::bit(st);
    }

    /// Merge two accumulators (associative, commutative, idempotent).
    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        Self {
            mask: self.mask | other.mask,
        }
    }

    /// Resolve the accumulated set of sample types into the promoted output [`SampleType`].
    pub const fn resolve(self) -> Option<SampleType> {
        use SampleType as T;
        if self.mask == 0 {
            return None;
        }
        if self.mask.is_power_of_two() {
            return Some(Self::ALL_TYPES[self.mask.trailing_zeros() as usize]);
        }
        if (self.mask & Self::ANY_FLOAT_MASK) != 0 {
            return Some(if !self.has_wide_input() {
                T::Float32
            } else {
                T::Float64
            });
        }
        let u64_b = (self.mask & Self::bit(T::Uint64)) != 0;
        let u32_b = (self.mask & Self::bit(T::Uint32)) != 0;
        let u16_b = (self.mask & (Self::bit(T::Uint12) | Self::bit(T::Uint16))) != 0;
        let u8_b = (self.mask
            & (Self::bit(T::Bool) | Self::bit(T::Uint1) | Self::bit(T::Uint4) | Self::bit(T::Uint8)))
            != 0;
        let max_u: u32 = if u64_b {
            64
        } else if u32_b {
            32
        } else if u16_b {
            16
        } else if u8_b {
            8
        } else {
            0
        };

        let i64_b = (self.mask & Self::bit(T::Int64)) != 0;
        let i32_b = (self.mask & Self::bit(T::Int32)) != 0;
        let i16_b = (self.mask & Self::bit(T::Int16)) != 0;
        let i8_b = (self.mask & Self::bit(T::Int8)) != 0;
        let max_s: u32 = if i64_b {
            64
        } else if i32_b {
            32
        } else if i16_b {
            16
        } else if i8_b {
            8
        } else {
            0
        };

        let out = match (max_s > 0, max_u > 0) {
            (false, true) => match max_u {
                8 => T::Uint8,
                16 => T::Uint16,
                32 => T::Uint32,
                _ => T::Uint64,
            },
            (true, false) => match max_s {
                8 => T::Int8,
                16 => T::Int16,
                32 => T::Int32,
                _ => T::Int64,
            },
            (true, true) => {
                if max_s == 64 && max_u < 64 {
                    T::Int64
                } else {
                    let needed = if max_u * 2 > max_s {
                        max_u * 2
                    } else {
                        max_s
                    };
                    match needed {
                        16 => T::Int16,
                        32 => T::Int32,
                        64 => T::Int64,
                        _ => T::Float64,
                    }
                }
            }
            (false, false) => return None,
        };
        Some(out)
    }
}

impl FromIterator<SampleType> for DtypeRule {
    fn from_iter<I: IntoIterator<Item = SampleType>>(iter: I) -> Self {
        let mut rule = Self::empty();
        for st in iter {
            rule.insert(st);
        }
        rule
    }
}

/// The type that holds the numbers of both, as numpy promotes them when it stacks bands.
#[inline]
pub fn wider_type(a: SampleType, b: SampleType) -> SampleType {
    DtypeRule::of(a)
        .merge(DtypeRule::of(b))
        .resolve()
        .unwrap_or(a)
}

/// Associatively promote any collection of [`SampleType`]s via [`DtypeRule`].
#[inline]
pub fn wider_type_many(types: impl IntoIterator<Item = SampleType>) -> Option<SampleType> {
    types.into_iter().collect::<DtypeRule>().resolve()
}

/// Split a top-level `where(cond, a, b)` call (ASCII case-insensitively) into its
/// `(then_branch, else_branch)` substrings.
fn where_branches(expr: &str) -> Option<(&str, &str)> {
    let trimmed = expr.trim();
    if trimmed.len() < 5 || !trimmed.as_bytes()[..5].eq_ignore_ascii_case(b"where") {
        return None;
    }
    let inner = trimmed[5..]
        .trim_start()
        .strip_prefix('(')?
        .strip_suffix(')')?;
    let mut depth = 0usize;
    let mut commas = [0usize; 2];
    let mut found = 0usize;
    for (idx, b) in inner.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => {
                // Closing paren before the final char means `where(...)` wasn't the outer expression.
                if depth == 0 {
                    return None;
                }
                depth -= 1;
            }
            b',' if depth == 0 => {
                if found < 2 {
                    commas[found] = idx;
                }
                found += 1;
            }
            _ => {}
        }
    }
    if depth == 0 && found == 2 {
        Some((inner[commas[0] + 1..commas[1]].trim(), inner[commas[1] + 1..].trim()))
    } else {
        None
    }
}

fn is_int_literal(expr: &str) -> bool {
    let s = expr.trim();
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && s.parse::<i32>().is_ok()
}

fn single_expr_type(expr: &str, read: SampleType) -> SampleType {
    let trimmed = expr.trim();
    if let Some((a, b)) = where_branches(trimmed) {
        let a_lit = is_int_literal(a);
        let b_lit = is_int_literal(b);
        if a_lit && b_lit {
            return SampleType::Int32;
        }
        let ta = single_expr_type(a, read);
        let tb = single_expr_type(b, read);
        // In numexpr, combining an integer literal with float32 keeps float32 (unlike numpy wider_type).
        return match (ta, tb) {
            (SampleType::Float32, SampleType::Int32) if b_lit => SampleType::Float32,
            (SampleType::Int32, SampleType::Float32) if a_lit => SampleType::Float32,
            _ => wider_type(ta, tb),
        };
    }
    if is_int_literal(trimmed) {
        return SampleType::Int32;
    }
    let whole = |e: &str| {
        if e.contains("**") {
            return false;
        }
        let bytes = e.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'/' || b == b'.' || b == b'^' {
                return false;
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                // Scientific notation (e.g. `1e2`, `5E-1`) produces float64 even without `.`.
                if i > 0 && bytes[i - 1].is_ascii_digit() {
                    return false;
                }
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &e[start..i];
                let is_band = ident
                    .strip_prefix(['b', 'B'])
                    .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()));
                let is_int_fn = matches!(
                    ident.to_ascii_lowercase().as_str(),
                    "bit" | "in" | "bitand" | "bitor" | "xor" | "bitxor" | "bitnot" | "shl" | "shr"
                );
                if !is_band && !is_int_fn {
                    return false;
                }
                continue;
            }
            i += 1;
        }
        true
    };
    // float32 stays float32 through operations and most functions; a literal with a
    // fraction/exponent promotes to float64 EXCEPT when it is the constant exponent of `**`
    // (numexpr compiles `pow(f32, float_const)` in single precision), and double-only numexpr
    // functions (`minimum`, `maximum`) promote to float64.
    let has_non_pow_float_literal = |e: &str| {
        let bytes = e.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            // Skip numeric literal immediately following `**` (e.g. `b1**0.5`, `b2**-1.5`).
            if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                }
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                continue;
            }
            if bytes[i] == b'.' {
                return true;
            }
            if bytes[i].is_ascii_digit()
                && i + 1 < bytes.len()
                && matches!(bytes[i + 1], b'e' | b'E')
            {
                return true;
            }
            i += 1;
        }
        false
    };
    let has_double_only_fn = |e: &str| {
        let bytes = e.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &e[start..i];
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len()
                    && bytes[j] == b'('
                    && (ident.eq_ignore_ascii_case("minimum")
                        || ident.eq_ignore_ascii_case("maximum"))
                {
                    return true;
                }
            } else {
                i += 1;
            }
        }
        false
    };
    let plain = |e: &str| !has_non_pow_float_literal(e) && !has_double_only_fn(e);
    if matches!(
        read,
        SampleType::Float16 | SampleType::Float32 | SampleType::CInt16 | SampleType::CFloat32
    ) && plain(trimmed)
    {
        SampleType::Float32
    } else if !whole(trimmed) {
        SampleType::Float64
    } else {
        match read {
            SampleType::Uint1
            | SampleType::Uint4
            | SampleType::Uint8
            | SampleType::Int8
            | SampleType::Uint12
            | SampleType::Uint16
            | SampleType::Int16 => SampleType::Int32,
            SampleType::Int64 => SampleType::Int64,
            _ => SampleType::Float64,
        }
    }
}

/// The type band math comes out in, as numexpr has it in TiTiler, from the type `read`
/// of the bands it is worked on: whole numbers of up to 16 bits stay whole, as 32-bit
/// ones, through sums, differences and products, and 32-bit floats stay so; a division, a
/// function or a fraction makes doubles; `where(cond, a, b)` takes its type from `(a, b)`.
pub fn band_math_type<'a>(
    expressions: impl Iterator<Item = &'a String>,
    read: SampleType,
) -> SampleType {
    let mut rule = DtypeRule::empty();
    for e in expressions {
        rule.insert(single_expr_type(e, read));
    }
    rule.resolve().unwrap_or(SampleType::Float64)
}

/// Default rescale range matching TiTiler's `dtype_ranges` when `?rescale=` is omitted.
pub fn default_rescale_for_dtype(st: SampleType, single: bool) -> (f32, f32) {
    st.reported_range()
        .unwrap_or(if single { (0.0, 1000.0) } else { (0.0, 1.0) })
}

/// The range of an integer sample type (`None` for floats), for the statistics read.
pub fn array_type_range(kind: SampleType) -> Option<(f64, f64)> {
    kind.storable_range()
}

/// Parse a NumPy dtype string for `?algorithm=cast&dtype=...`.
pub fn cast_type(dtype: Option<&str>) -> Option<SampleType> {
    let st = SampleType::from_numpy_name(dtype.unwrap_or("uint8"))?;
    match st {
        SampleType::Bool
        | SampleType::Uint1
        | SampleType::Uint4
        | SampleType::Uint12
        | SampleType::Uint64
        | SampleType::Int64
        | SampleType::Float16
        | SampleType::CInt16
        | SampleType::CInt32
        | SampleType::CFloat32
        | SampleType::CFloat64 => None,
        _ => Some(st),
    }
}

/// A number put in an integer `kind` as numpy's `astype` puts it: truncated toward zero
/// and, in types of up to 16 bits, wrapped around the type's range (300 is 44 and -1 is 255
/// in uint8), by way of a 32-bit integer as numpy converts; other types take it as it is.
pub fn astype(kind: SampleType, v: f64) -> f64 {
    use SampleType as T;
    // `as i32` truncates and saturates, and makes nothing of NaN, as numpy's conversion does.
    let whole = v as i32;
    match kind {
        T::Uint8 => f64::from(whole as u8),
        T::Int8 => f64::from(whole as i8),
        T::Uint16 => f64::from(whole as u16),
        T::Int16 => f64::from(whole as i16),
        _ => v,
    }
}

/// Round to the nearest and hold to `kind`'s range, as GDAL puts a resampled value into an
/// integer type (where [`astype`] would wrap a cubic kernel's undershoot around).
pub fn round_into(kind: SampleType) -> fn(f64) -> f64 {
    use SampleType as T;
    match kind {
        T::Bool | T::Uint1 => |v: f64| v.round().clamp(0.0, 1.0),
        T::Uint4 => |v: f64| v.round().clamp(0.0, 15.0),
        T::Uint8 => |v: f64| v.round().clamp(0.0, 255.0),
        T::Int8 => |v: f64| v.round().clamp(-128.0, 127.0),
        T::Uint12 => |v: f64| v.round().clamp(0.0, 4095.0),
        T::Uint16 => |v: f64| v.round().clamp(0.0, 65_535.0),
        T::Int16 => |v: f64| v.round().clamp(-32_768.0, 32_767.0),
        T::Uint32 => |v: f64| v.round().clamp(0.0, 4_294_967_295.0),
        T::Int32 => |v: f64| v.round().clamp(-2_147_483_648.0, 2_147_483_647.0),
        _ => f64::round,
    }
}

/// [`round_into`] for the values of one scene, applied before they are stacked or enter a
/// mosaic's pixel selection. TiTiler reads each asset into its own type, so GDAL rounds a
/// resampled value into an integer type per scene; the selection then works on those whole
/// numbers and its result is cast back with truncation. Rounding at encode time instead would
/// make a `mean` of 19.5 into 20 where TiTiler gives 19.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneRounding {
    lo: f64,
    hi: f64,
}

impl SceneRounding {
    /// The rounding for a scene read in `kind`, or `None` when its values stay as they are:
    /// `whole` is false (unscaled, band math, or not the bands as read; see
    /// [`crate::plan::dims::reads_whole_numbers`]), the read is nearest (whole already), or
    /// `kind` is not an integer type.
    pub fn of(whole: bool, kind: SampleType, resample: cogzilla_kernel::ResampleMode) -> Option<Self> {
        if !whole || resample == cogzilla_kernel::ResampleMode::Nearest {
            return None;
        }
        let (lo, hi) = kind.storable_range()?;
        Some(Self { lo, hi })
    }

    /// Round one value to the nearest and hold it to the type's range (NaN stays NaN).
    #[inline(always)]
    pub fn apply(self, v: f64) -> f64 {
        v.round_within(self.lo, self.hi)
    }

    /// [`Self::apply`] for an `f32` or `f64` sample, in its own precision.
    #[inline(always)]
    pub fn apply_to<T: RoundSample>(self, v: T) -> T {
        v.round_within(self.lo, self.hi)
    }

    /// [`Self::apply`] over one scene's values in place.
    pub fn apply_all(self, values: &mut [f64]) {
        for v in values {
            *v = self.apply(*v);
        }
    }
}

/// A sample [`SceneRounding`] rounds without leaving its own precision: an `f32` rounds to
/// the same whole number as through `f64`, and the bounds of the 32-bit types land on the
/// same `f32` either way.
pub trait RoundSample: Copy {
    fn round_within(self, lo: f64, hi: f64) -> Self;
}

// Compares rather than `clamp`, whose bounds check stays in a per-pixel loop and keeps it
// from holding its state in registers; a NaN fails both and stays NaN.
impl RoundSample for f32 {
    #[inline(always)]
    fn round_within(self, lo: f64, hi: f64) -> f32 {
        let (lo, hi, v) = (lo as f32, hi as f32, self.round());
        if v < lo { lo } else if v > hi { hi } else { v }
    }
}

impl RoundSample for f64 {
    #[inline(always)]
    fn round_within(self, lo: f64, hi: f64) -> f64 {
        let v = self.round();
        if v < lo { lo } else if v > hi { hi } else { v }
    }
}

/// Request-query abstraction consumed by [`ArrayRule::of`].
pub trait ArrayRuleQuery {
    fn algorithm(&self) -> Option<&str>;
    fn cast_dtype(&self) -> Option<&str>;
    fn has_expr_raw(&self) -> bool;
    fn has_asset_exprs(&self) -> bool;
    fn unscale(&self) -> bool;
    fn is_resampled(&self) -> bool;
    fn is_shown(&self) -> bool;
}

/// What decides the type of an array across `/cog`, `/stac`, `/mosaicjson`, and `/searches`,
/// read from the request.
#[derive(Debug, Clone, PartialEq)]
pub enum ArrayRule {
    /// The bands as they were read, in the type that holds them all; float32 once unscaled.
    /// `resampled`: read with a resampling other than nearest, so a value may fall between
    /// whole numbers.
    Data { unscale: bool, resampled: bool },
    /// Band math over them.
    Math { unscale: bool },
    /// An algorithm's output, typed as TiTiler's algorithm types it: its name, lowercase,
    /// and for `cast` the type asked (`None` when what was asked is not a type).
    Algorithm { name: String, cast: Option<SampleType>, unscale: bool, resampled: bool },
    /// A `/searches` pixel-selection mosaic fold (`stdev` → float64, `count` → uint8,
    /// named spectral index → float32, else band math or widened read type).
    Selection { unscale: bool, selection: Selection, index: bool },
}

impl ArrayRule {
    /// The rule for a request, or none when what was asked turns the values into a
    /// picture's bytes (a rescale, a colour map, a colour formula), or does band math on
    /// single assets: those arrays are written as they are.
    pub fn of(q: &impl ArrayRuleQuery) -> Option<Self> {
        let emits_color_bytes = q
            .algorithm()
            .and_then(crate::algorithms::lookup_algorithm)
            .is_some_and(|def| def.emits_color_bytes());
        if (!emits_color_bytes && q.is_shown()) || q.has_asset_exprs() {
            return None;
        }
        let resampled = q.is_resampled();
        if let Some(name) = q.algorithm() {
            let cast = cast_type(q.cast_dtype());
            return Some(Self::Algorithm {
                name: name.to_string(),
                cast,
                unscale: q.unscale(),
                resampled,
            });
        }
        Some(if q.has_expr_raw() {
            Self::Math { unscale: q.unscale() }
        } else {
            Self::Data { unscale: q.unscale(), resampled }
        })
    }

    /// Whether the rule reads the bands with their scale and offset applied.
    pub fn unscales(&self) -> bool {
        match self {
            Self::Data { unscale, .. }
            | Self::Math { unscale }
            | Self::Algorithm { unscale, .. }
            | Self::Selection { unscale, .. } => *unscale,
        }
    }

    /// The type for bands read as `reads`, with `expression` the band math as worked on
    /// (`b1`, `b2`, ... after any asset names are rewritten), several separated by `;`.
    pub fn kind(&self, reads: &[SampleType], expression: Option<&str>) -> Option<SampleType> {
        let parts: Option<Vec<String>> =
            expression.map(|e| e.split(';').map(str::to_string).collect());
        self.kind_with_exprs(reads, parts.as_ref().map(|p| p.iter()))
    }

    /// Like [`Self::kind`], taking pre-split expression strings directly (zero extra allocation
    /// for callers that already hold expression slices or iterators).
    pub fn kind_with_exprs<'a>(
        &self,
        reads: &[SampleType],
        expressions: Option<impl Iterator<Item = &'a String>>,
    ) -> Option<SampleType> {
        if reads.is_empty() {
            return None;
        }
        let read = if self.unscales() {
            SampleType::Float32
        } else {
            let widened = wider_type_many(reads.iter().copied())?;
            if widened.is_complex() {
                if widened.needs_f64() { SampleType::Float64 } else { SampleType::Float32 }
            } else {
                widened
            }
        };
        match self {
            Self::Data { .. } => Some(read),
            Self::Math { .. } => Some(band_math_type(expressions?, read)),
            Self::Algorithm { name, cast, .. } => {
                // Over band math, the algorithm works on the expression's outputs, in their type.
                let read = match expressions {
                    Some(exprs) => band_math_type(exprs, read),
                    None => read,
                };
                algorithm_type(name, *cast, read)
            }
            Self::Selection { selection, index, .. } => {
                if selection.is_dispersion() {
                    Some(SampleType::Float64)
                } else if matches!(selection, Selection::Count) {
                    Some(SampleType::Uint8)
                } else if *index {
                    Some(SampleType::Float32)
                } else {
                    match expressions {
                        Some(exprs) => Some(band_math_type(exprs, read)),
                        None => Some(read),
                    }
                }
            }
        }
    }

    /// Staged typing for per-asset band math (`own` per asset in `reads`), stacked via numpy
    /// promotion, optionally followed by a request-level `expression`, and finally any `Algorithm`.
    pub fn staged_kind(
        &self,
        reads: &[SampleType],
        own: &[Option<String>],
        request: &str,
    ) -> Option<SampleType> {
        if own.len() != reads.len() {
            return None;
        }
        let unscale = self.unscales();
        let mut stacked_rule = DtypeRule::empty();
        for (own, read) in own.iter().zip(reads) {
            let t = match own {
                Some(expr) => Self::Math { unscale }.kind(&[*read], Some(expr))?,
                None => Self::Data { unscale, resampled: false }.kind(&[*read], None)?,
            };
            stacked_rule.insert(t);
        }
        let stacked = stacked_rule.resolve()?;
        let after_math = if request.is_empty() {
            stacked
        } else {
            let parts: Vec<String> = request.split(';').map(str::to_string).collect();
            let whole = band_math_type(parts.iter(), SampleType::Uint16) == SampleType::Int32;
            if stacked == SampleType::Int32 && whole {
                SampleType::Int32
            } else {
                band_math_type(parts.iter(), stacked)
            }
        };
        if let Self::Algorithm { name, cast, .. } = self {
            algorithm_type(name, *cast, after_math)
        } else {
            Some(after_math)
        }
    }

    /// How each number is rounded before it is put in `kind`: TiTiler's `cast` truncates
    /// (`astype`), `ceil` and `floor` round up and down first, and all three wrap around the
    /// range of a small integer type ([`astype`]). The bands as read with a resampling, and
    /// their `min` and `max`, round to the nearest: GDAL puts a resampled value into an
    /// integer band's type that way (a value read with nearest is whole already, and is put
    /// as it is). `None` for anything else.
    pub fn rounding(&self, kind: SampleType) -> Option<fn(f64) -> f64> {
        kind.storable_range()?;
        match self {
            Self::Data { unscale: false, resampled: true } => Some(round_into(kind)),
            Self::Algorithm { name, unscale: false, resampled: true, .. }
                if matches!(name.as_str(), "min" | "max") =>
            {
                Some(round_into(kind))
            }
            Self::Algorithm { name, unscale: false, .. }
                if matches!(name.to_ascii_lowercase().as_str(), "pansharpen" | "pan_sharpen") =>
            {
                Some(round_into(kind))
            }
            Self::Algorithm { name, .. } => match name.as_str() {
                "cast" => Some(f64::trunc),
                "ceil" => Some(f64::ceil),
                "floor" => Some(f64::floor),
                _ => None,
            },
            _ => None,
        }
    }
}

/// The type TiTiler's algorithm `name` writes its output in, from the type `read` of the
/// bands it works on (derived from [`crate::algorithms::ALGORITHMS`]).
fn algorithm_type(name: &str, cast: Option<SampleType>, read: SampleType) -> Option<SampleType> {
    crate::algorithms::lookup_algorithm(name)?.out_dtype.resolve(cast, read)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_bands_take_the_type_that_holds_them_all() {
        use SampleType as T;
        for (a, b, both) in [
            (T::Uint8, T::Uint16, T::Uint16),
            (T::Uint16, T::Int16, T::Int32),
            (T::Uint8, T::Int8, T::Int16),
            (T::Uint8, T::Int16, T::Int16),
            (T::Uint8, T::Int32, T::Int32),
            (T::Int8, T::Int16, T::Int16),
            (T::Uint16, T::Float32, T::Float32),
            (T::Uint32, T::Float32, T::Float64),
            (T::Float32, T::Float64, T::Float64),
            (T::Uint32, T::Int32, T::Int64),
            (T::Uint64, T::Int32, T::Float64),
            (T::Uint8, T::Uint8, T::Uint8),
            (T::Uint16, T::Uint32, T::Uint32),
        ] {
            assert_eq!(wider_type(a, b), both, "{a:?} with {b:?}");
            assert_eq!(wider_type(b, a), both, "{b:?} with {a:?}");
        }
    }

    #[test]
    fn band_math_keeps_whole_numbers_whole_until_it_divides() {
        use SampleType as T;
        let kind = |e: &str, read| band_math_type(std::iter::once(&e.to_string()), read);
        assert_eq!(kind("b1*2", T::Uint16), T::Int32);
        assert_eq!(kind("b1+b2", T::Int16), T::Int32);
        assert_eq!(kind("b1+b2", T::Float16), T::Float32);
        assert_eq!(kind("b1*2", T::Int64), T::Int64);
        assert_eq!(kind("b1/2", T::Uint16), T::Float64);
        assert_eq!(kind("b1*0.5", T::Uint8), T::Float64);
        assert_eq!(kind("sqrt(b1)", T::Uint8), T::Float64);
        assert_eq!(kind("b1/2", T::Float32), T::Float32);
        assert_eq!(kind("b1*0.5", T::Float32), T::Float64);
        assert_eq!(kind("minimum(b1,b2)+maximum(b2,b3)", T::Float32), T::Float64);
        assert_eq!(kind("b1*2", T::Int32), T::Float64);
        assert_eq!(kind("b1**-1", T::Uint16), T::Float64);
        assert_eq!(kind("b1^-1", T::Uint8), T::Float64);
        assert_eq!(kind("b1**3", T::Uint16), T::Float64);
        assert_eq!(kind("b1**-1", T::Float32), T::Float32);
        assert_eq!(kind("(b1**0.5)+(b2**1.5)", T::Float32), T::Float32);
        assert_eq!(kind("(b1**0.5)+0.1", T::Float32), T::Float64);
        assert_eq!(kind("b1**0.5", T::Uint8), T::Float64);
        for read in [T::Uint8, T::Uint16, T::Int16, T::Float32, T::Float64] {
            assert_eq!(kind("where((b1>0.1)&(b2<0.3),1,0)", read), T::Int32, "{read:?}");
        }
        assert_eq!(kind("where((b1>0.25)|(b3>0.25),b1,b2)", T::Float32), T::Float32);
        assert_eq!(kind("where((b1>0.25)|(b3>0.25),b1,b2)", T::Uint8), T::Int32);
        assert_eq!(kind("where(b1>0.5,b1,0)", T::Float32), T::Float32);
        assert_eq!(kind("where(b1>0.5,b1,0.5)", T::Float32), T::Float64);
        assert_eq!(kind("where(b1>0.5,1,0)+0.5", T::Float32), T::Float64);
    }

    #[test]
    fn staged_kind_handles_mixed_types_unscale_and_algorithms() {
        use SampleType as T;
        let math = ArrayRule::Math { unscale: false };
        assert_eq!(
            math.staged_kind(&[T::Uint16, T::Float32], &[Some("b1*2".into()), None], ""),
            Some(T::Float64)
        );
        assert_eq!(
            math.staged_kind(&[T::Uint16, T::Uint16], &[Some("b1*2".into()), None], "b1+b2"),
            Some(T::Int32)
        );
        let floor = ArrayRule::Algorithm {
            name: "floor".into(),
            cast: None,
            unscale: false,
            resampled: false,
        };
        assert_eq!(
            floor.staged_kind(&[T::Uint16, T::Uint16], &[Some("b1*2".into()), None], ""),
            Some(T::Uint8)
        );
        assert_eq!(
            floor.staged_kind(&[T::Uint16], &[Some("b1*2".into())], "b1+1"),
            Some(T::Uint8)
        );
        let max_alg = ArrayRule::Algorithm {
            name: "max".into(),
            cast: None,
            unscale: false,
            resampled: false,
        };
        assert_eq!(
            max_alg.staged_kind(&[T::Uint16], &[Some("b1/2".into())], ""),
            Some(T::Float64)
        );
        let math_unscale = ArrayRule::Math { unscale: true };
        assert_eq!(
            math_unscale.staged_kind(&[T::Uint16, T::Uint16], &[Some("b1*2".into()), None], ""),
            Some(T::Float32)
        );
    }

    #[test]
    fn round_into_matches_storable_range_across_all_variants() {
        use SampleType as T;
        let all = [
            T::Bool,
            T::Uint1,
            T::Uint4,
            T::Uint8,
            T::Int8,
            T::Uint12,
            T::Uint16,
            T::Int16,
            T::Uint32,
            T::Int32,
            T::Uint64,
            T::Int64,
            T::Float16,
            T::Float32,
            T::Float64,
        ];
        for kind in all {
            let f = round_into(kind);
            match (kind, kind.storable_range()) {
                (T::Uint64 | T::Int64, Some(_)) | (_, None) => {
                    assert_eq!(f(12.6), 13.0, "{kind:?}: round_into should round");
                }
                (_, Some((lo, hi))) => {
                    assert_eq!(f(lo - 100.0), lo, "{kind:?}: lower clamp must match storable_range");
                    assert_eq!(f(hi + 100.0), hi, "{kind:?}: upper clamp must match storable_range");
                    assert_eq!(f(lo + 0.6), lo + 1.0, "{kind:?}: midpoint rounds to nearest");
                }
            }
        }
    }

    #[test]
    fn selection_and_math_dtype_matrix_is_uniform_across_families() {
        use SampleType as T;
        for (expr, unscale, expected) in [
            ("b1+b2", false, T::Int32),
            ("b1+b2", true, T::Float32),
            ("b1&8", false, T::Int32),
            ("b1<<2", false, T::Int32),
            ("bitand(b1,24)", false, T::Int32),
            ("xor(b1,b2)", false, T::Int32),
            ("bit(b1,3)", false, T::Int32),
            ("in(b1,3,8,9)", false, T::Int32),
            ("b1/b2", false, T::Float64),
            ("b1/b2", true, T::Float32),
            ("b1*0.5", false, T::Float64),
            ("b1*0.5", true, T::Float64),
        ] {
            assert_eq!(
                ArrayRule::Math { unscale }.kind(&[T::Uint16], Some(expr)),
                Some(expected),
                "Math ({expr}, unscale={unscale})"
            );
            assert_eq!(
                ArrayRule::Selection { unscale, selection: Selection::First, index: false }
                    .kind(&[T::Uint16], Some(expr)),
                Some(expected),
                "Selection::First ({expr}, unscale={unscale})"
            );
        }

        assert_eq!(
            ArrayRule::Selection { unscale: false, selection: Selection::Stdev, index: false }
                .kind(&[T::Uint16], Some("b1+b2")),
            Some(T::Float64)
        );
        assert_eq!(
            ArrayRule::Selection { unscale: false, selection: Selection::Iqr, index: false }
                .kind(&[T::Uint16], None),
            Some(T::Float64)
        );
        assert_eq!(
            ArrayRule::Selection {
                unscale: false,
                selection: Selection::Percentile(25),
                index: false,
            }
            .kind(&[T::Uint16], None),
            Some(T::Uint16)
        );
        assert_eq!(
            ArrayRule::Selection {
                unscale: true,
                selection: Selection::Percentile(25),
                index: false,
            }
            .kind(&[T::Uint16], None),
            Some(T::Float32)
        );
        assert_eq!(
            ArrayRule::Selection { unscale: true, selection: Selection::Count, index: true }
                .kind(&[T::Float32], Some("b1/b2")),
            Some(T::Uint8)
        );
        assert_eq!(
            ArrayRule::Selection { unscale: false, selection: Selection::First, index: true }
                .kind(&[T::Uint16], None),
            Some(T::Float32)
        );
        assert_eq!(
            ArrayRule::Selection { unscale: false, selection: Selection::First, index: false }
                .kind(&[T::Uint16], None),
            Some(T::Uint16)
        );
        assert_eq!(
            ArrayRule::Selection { unscale: true, selection: Selection::First, index: false }
                .kind(&[T::Uint16], None),
            Some(T::Float32)
        );
    }

    #[test]
    fn dtype_rule_is_associative_commutative_and_preserves_intended_types() {
        use SampleType as T;

        // Every permutation and partition of [Uint16, Int16, Float32] must resolve to Float32
        // (both 16-bit integers fit losslessly in Float32; pairwise folding wrongly produced Float64
        // by promoting Uint16+Int16 -> Int32 first).
        let perms = [
            [T::Uint16, T::Int16, T::Float32],
            [T::Uint16, T::Float32, T::Int16],
            [T::Int16, T::Uint16, T::Float32],
            [T::Int16, T::Float32, T::Uint16],
            [T::Float32, T::Uint16, T::Int16],
            [T::Float32, T::Int16, T::Uint16],
        ];
        for p in perms {
            assert_eq!(wider_type_many(p), Some(T::Float32), "perm {p:?}");
            let left = DtypeRule::of(p[0]).merge(DtypeRule::of(p[1])).merge(DtypeRule::of(p[2]));
            let right = DtypeRule::of(p[0]).merge(DtypeRule::of(p[1]).merge(DtypeRule::of(p[2])));
            assert_eq!(left.resolve(), Some(T::Float32));
            assert_eq!(right.resolve(), Some(T::Float32));
            assert_eq!(
                ArrayRule::Data { unscale: false, resampled: false }.kind(&p, None),
                Some(T::Float32)
            );
        }

        // An actual Int32 combined with Float32 must still promote to Float64 regardless of order.
        let with_i32 = [
            [T::Uint16, T::Int16, T::Int32, T::Float32],
            [T::Float32, T::Int32, T::Int16, T::Uint16],
            [T::Int32, T::Float32, T::Uint16, T::Int16],
        ];
        for p in with_i32 {
            assert_eq!(wider_type_many(p), Some(T::Float64), "with_i32 {p:?}");
        }

        // Pure integer mix [Uint16, Int16] still resolves to Int32.
        assert_eq!(wider_type_many([T::Uint16, T::Int16]), Some(T::Int32));
        assert_eq!(wider_type_many([T::Int16, T::Uint16]), Some(T::Int32));
        // Empty resolves to None.
        assert_eq!(DtypeRule::empty().resolve(), None);
        // Single element returns itself unchanged.
        for st in DtypeRule::ALL_TYPES {
            assert_eq!(DtypeRule::of(st).resolve(), Some(st));
        }
    }

    #[test]
    fn band_math_type_is_case_insensitive_for_minimum_maximum_and_int_fns() {
        use SampleType as T;

        // `minimum`/`maximum` promote Float32 to Float64 regardless of case or whitespace before `(`.
        for expr in [
            "minimum(b1,b2)",
            "MINIMUM(b1,b2)",
            "Minimum(b1, b2)",
            "MiNiMuM (b1, b2)",
            "maximum(b1,b2)",
            "MAXIMUM(b1,b2)",
            "Maximum (B1, B2)",
        ] {
            assert_eq!(
                ArrayRule::Math { unscale: false }.kind(&[T::Float32], Some(expr)),
                Some(T::Float64),
                "Float32 `{expr}` must promote to Float64"
            );
        }

        // Mixed-case band names, integer bitwise helpers, and `where` match lowercase output dtypes.
        for expr in [
            "B1+B2",
            "BITAND(B1, 24)",
            "IN(B1, 3, 8, 9)",
            "Where(b1>0, B1, 0)",
        ] {
            assert_eq!(
                ArrayRule::Math { unscale: false }.kind(&[T::Uint16], Some(expr)),
                Some(T::Int32),
                "Uint16 `{expr}` must stay Int32"
            );
        }
    }
}
