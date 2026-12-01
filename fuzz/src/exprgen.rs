//! Band-math expressions built from fuzzer bytes, for the expression differentials.
//!
//! Every operator is written fully parenthesised, so the text means the same thing whatever
//! precedence table reads it; precedence itself is covered by the parser's own corpus.

use arbitrary::{Result, Unstructured};

/// What the generator may write.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// Everything the tile VM compiles point-wise: floats, division, transcendentals.
    Wide,
    /// Whole numbers and operations that are exact on them in both `f32` and `f64`, so the
    /// two evaluators have to agree to the last bit. Each node carries a bound on its
    /// magnitude and anything that could pass 2^24 is replaced by a leaf.
    Exact,
}

const EXACT_LIMIT: u64 = 1 << 24;

const WIDE_CONSTS: &[&str] = &[
    "0", "1", "2", "3", "7", "10", "255", "256", "65535", "0.5", "0.1", "1.5", "2.5", "1e-6",
    "1e-13", "1e6", "1e30", "3.14159", "100000",
];

const WIDE_FN1: &[&str] = &[
    "abs", "sqrt", "exp", "expm1", "log", "log10", "log1p", "log2", "ln", "sin", "cos", "tan",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "floor", "ceil", "round", "trunc",
    "sign", "isnan", "isinf", "isfinite", "bitnot", "db",
];

const WIDE_FN2: &[&str] = &[
    "minimum", "maximum", "min", "max", "arctan2", "bitand", "bitor", "bitxor", "xor", "shl",
    "shr", "bit",
];

const WIDE_BIN: &[&str] = &[
    "+", "-", "*", "/", "**", "//", "%", "<", "<=", ">", ">=", "==", "!=", "&", "|", "<<", ">>",
];

pub struct Gen<'a, 'b> {
    u: &'a mut Unstructured<'b>,
    bands: u8,
    dialect: Dialect,
    pub out: String,
}

impl<'a, 'b> Gen<'a, 'b> {
    pub fn new(u: &'a mut Unstructured<'b>, bands: u8, dialect: Dialect) -> Self {
        Self {
            u,
            bands: bands.max(1),
            dialect,
            out: String::new(),
        }
    }

    /// One expression of at most `depth` nested operators.
    pub fn expr(&mut self, depth: u8) -> Result<()> {
        match self.dialect {
            Dialect::Wide => self.wide(depth),
            Dialect::Exact => self.exact(depth).map(|_| ()),
        }
    }

    fn band(&mut self) -> Result<()> {
        let b = self.u.int_in_range(1..=self.bands)?;
        self.out.push('b');
        self.out.push_str(&b.to_string());
        Ok(())
    }

    fn wide(&mut self, depth: u8) -> Result<()> {
        if depth == 0 || self.u.ratio(1, 4)? {
            if self.u.ratio(2, 3)? {
                return self.band();
            }
            self.out.push_str(self.u.choose(WIDE_CONSTS)?);
            return Ok(());
        }
        match self.u.int_in_range(0..=9u8)? {
            0..=4 => {
                let op = *self.u.choose(WIDE_BIN)?;
                self.out.push('(');
                self.wide(depth - 1)?;
                self.out.push_str(op);
                self.wide(depth - 1)?;
                self.out.push(')');
            }
            5 => {
                self.out.push_str(self.u.choose(&["(-", "(~", "(+"])?);
                self.wide(depth - 1)?;
                self.out.push(')');
            }
            6 => {
                self.out.push_str(self.u.choose(WIDE_FN1)?);
                self.out.push('(');
                self.wide(depth - 1)?;
                self.out.push(')');
            }
            7 => {
                self.out.push_str(self.u.choose(WIDE_FN2)?);
                self.out.push('(');
                self.wide(depth - 1)?;
                self.out.push(',');
                self.wide(depth - 1)?;
                self.out.push(')');
            }
            8 => {
                self.out.push_str("where(");
                self.wide(depth - 1)?;
                self.out.push(',');
                self.wide(depth - 1)?;
                self.out.push(',');
                self.wide(depth - 1)?;
                self.out.push(')');
            }
            _ => {
                self.out.push_str(self.u.choose(&["in(", "clip("])?);
                self.wide(depth - 1)?;
                for _ in 0..2 {
                    self.out.push(',');
                    self.out.push_str(self.u.choose(WIDE_CONSTS)?);
                }
                self.out.push(')');
            }
        }
        Ok(())
    }

    /// A small non-negative constant, never zero when `nonzero`.
    fn small(&mut self, nonzero: bool) -> Result<u64> {
        let lo = u8::from(nonzero);
        let c = self.u.int_in_range(lo..=16u8)?;
        self.out.push_str(&c.to_string());
        Ok(u64::from(c))
    }

    /// Writes a value and returns a bound on its magnitude.
    fn exact(&mut self, depth: u8) -> Result<u64> {
        if depth == 0 || self.u.ratio(1, 4)? {
            if self.u.ratio(2, 3)? {
                self.band()?;
                return Ok(crate::exprgen::EXACT_BAND_MAX);
            }
            return self.small(false);
        }
        let start = self.out.len();
        let bound = match self.u.int_in_range(0..=13u8)? {
            0 | 1 => {
                let op = *self.u.choose(&["+", "-"])?;
                self.out.push('(');
                let a = self.exact(depth - 1)?;
                self.out.push_str(op);
                let b = self.exact(depth - 1)?;
                self.out.push(')');
                a + b
            }
            2 => {
                self.out.push('(');
                let a = self.exact(depth - 1)?;
                self.out.push('*');
                let b = self.exact(depth - 1)?;
                self.out.push(')');
                a.saturating_mul(b)
            }
            3 => {
                let op = *self.u.choose(&["//", "%"])?;
                self.out.push('(');
                let a = self.exact(depth - 1)?;
                self.out.push_str(op);
                let b = self.small(true)?;
                self.out.push(')');
                a.max(b) + 1
            }
            4 => {
                self.out.push_str("(-");
                let a = self.exact(depth - 1)?;
                self.out.push(')');
                a
            }
            5 => {
                self.out.push_str(self.u.choose(&["abs(", "floor(", "ceil(", "round("])?);
                let a = self.exact(depth - 1)?;
                self.out.push(')');
                a
            }
            6 => {
                self.out.push_str(self.u.choose(&["minimum(", "maximum("])?);
                let a = self.exact(depth - 1)?;
                self.out.push(',');
                let b = self.exact(depth - 1)?;
                self.out.push(')');
                a.max(b)
            }
            7 | 8 => {
                self.cond(depth - 1)?;
                1
            }
            9 => {
                self.out.push_str("where(");
                self.cond(depth - 1)?;
                self.out.push(',');
                let a = self.exact(depth - 1)?;
                self.out.push(',');
                let b = self.exact(depth - 1)?;
                self.out.push(')');
                a.max(b)
            }
            10 => {
                // Bit operations on whole numbers: both sides are kept non-negative.
                self.out.push_str(self.u.choose(&["bitand(", "bitor(", "bitxor(", "xor("])?);
                self.out.push_str("abs(");
                let a = self.exact(depth - 1)?;
                self.out.push_str("),abs(");
                let b = self.exact(depth - 1)?;
                self.out.push_str("))");
                (a.max(b) + 1).next_power_of_two()
            }
            11 => {
                self.out.push_str("shl(abs(");
                let a = self.exact(depth - 1)?;
                self.out.push_str("),");
                let k = self.u.int_in_range(0..=4u8)?;
                self.out.push_str(&k.to_string());
                self.out.push(')');
                a << k
            }
            12 => {
                self.out.push_str(self.u.choose(&["shr(abs(", "bit(abs("])?);
                let a = self.exact(depth - 1)?;
                self.out.push_str("),");
                let k = self.u.int_in_range(0..=8u8)?;
                self.out.push_str(&k.to_string());
                self.out.push(')');
                a
            }
            _ => {
                self.out.push_str("in(");
                self.exact(depth - 1)?;
                for _ in 0..3 {
                    self.out.push(',');
                    self.small(false)?;
                }
                self.out.push(')');
                1
            }
        };
        if bound >= EXACT_LIMIT {
            self.out.truncate(start);
            self.band()?;
            return Ok(EXACT_BAND_MAX);
        }
        Ok(bound)
    }

    /// A comparison, or comparisons joined with `&`, `|` and `~`.
    fn cond(&mut self, depth: u8) -> Result<()> {
        if depth > 0 && self.u.ratio(1, 3)? {
            if self.u.ratio(1, 3)? {
                self.out.push_str("(~");
                self.cond(depth - 1)?;
                self.out.push(')');
            } else {
                let op = *self.u.choose(&["&", "|"])?;
                self.out.push('(');
                self.cond(depth - 1)?;
                self.out.push_str(op);
                self.cond(depth - 1)?;
                self.out.push(')');
            }
            return Ok(());
        }
        let op = *self.u.choose(&["<", "<=", ">", ">=", "==", "!="])?;
        let depth = depth.saturating_sub(1);
        self.out.push('(');
        self.exact(depth)?;
        self.out.push_str(op);
        self.exact(depth)?;
        self.out.push(')');
        Ok(())
    }
}

/// The largest band value the exact dialect is evaluated on.
pub const EXACT_BAND_MAX: u64 = 4095;
