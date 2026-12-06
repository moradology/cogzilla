//! TiTiler's band math on pixel values: expressions over `b1..bn`, the stacked bands of the
//! assets that were asked for, evaluated in double precision as numexpr does.
//!
//! `b1+b2;b2-b1` gives two values. Each result is described by the expression with every
//! `bN` replaced by that band's description (`red_b1+nir_b1`).
//!
//! Beyond arithmetic, numexpr's grammar is read as numexpr reads it: comparisons (true is 1),
//! `&`, `|` and `~` (on comparisons, logic; on whole numbers, bits), `//`, `where(c, a, b)`,
//! and its functions of one and two arguments. A program that uses any of that says so
//! ([`Program::plain`]): band math over planes, whose arrays are typed from the expression's
//! text, reads plain arithmetic only.
//!
//! Parsing delegates to [`crate::expr_ast`] so `point_expr` and [`crate::expr_vm`] share one
//! canonical tokenizer and precedence grammar.

use crate::expr_ast::{
    BinaryOp, CmpOp, Expr, ExprDialect, ResolvedCall, UnaryOp, parse_expr, push_unique,
};

/// A parsed expression: one tree per `;`-separated part.
pub struct Program {
    /// Each part's tree, its text, the bands it reads (by index), and its numexpr result kind.
    parts: Vec<(Node, String, Box<[usize]>, Kind)>,
    /// Whether any part goes beyond arithmetic and the first functions.
    extended: bool,
}

impl std::fmt::Debug for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let exprs: Vec<&str> = self.parts.iter().map(|(_, s, _, _)| s.as_str()).collect();
        f.debug_struct("Program")
            .field("parts", &exprs)
            .field("extended", &self.extended)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
enum Node {
    Num(f64),
    Band(usize),
    Neg(Box<Node>),
    Bin(u8, Box<Node>, Box<Node>),
    Call(fn(f64) -> f64, Box<Node>),
    /// Anything beyond arithmetic, boxed so that a node stays as small as plain band math,
    /// whose loop over a plane's pixels walks these trees, needs it.
    More(Box<More>),
}

#[derive(Debug, Clone, Copy)]
enum BitOp {
    And,
    Or,
    Xor,
}

#[derive(Debug, Clone, Copy)]
enum Predicate {
    Finite,
    Nan,
    Inf,
}

#[derive(Debug, Clone)]
enum More {
    Call2(fn(f64, f64) -> f64, Node, Node),
    /// A comparison, 1 where it holds and 0 where not.
    Cmp(CmpOp, Node, Node),
    /// A float classification predicate (`isfinite`, `isnan`, `isinf`), 1 where it holds and 0 where not.
    Predicate(Predicate, Node),
    /// `&`, `|`, or `xor`: logic over comparisons/predicates, bits over whole numbers.
    Bits(BitOp, Node, Node),
    /// `<<` (`true`) or `>>` (`false`): bit shifts over whole numbers.
    Shift(bool, Node, Node),
    /// Logical NOT (`~` over a boolean expression, resolved during lowering): `1.0 - v`.
    LogicalNot(Node),
    /// Bitwise integer two's-complement NOT (`bitnot(x)` or `~` over a numeric expression).
    BitNotInt(Node),
    /// `bit(x, k)`: `1.0` when bit `k` (`0..32`) is set, else `0.0`.
    Bit(Node, Node),
    /// `in(x, v1, ..., vN)`: `1.0` when `x` equals any candidate, else `0.0`.
    In(Node, Box<[Node]>),
    /// Python's floor division, which numexpr follows.
    FloorDiv(Node, Node),
    Where(Node, Node, Node),
}

/// The type numexpr gives a result over bands of whole numbers, narrowest first: numpy
/// stacks a program's results in the widest of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Bool,
    Whole,
    Double,
}

/// `x` as a whole number for numexpr's bit operations, which take no fractions.
/// Exact integer range of IEEE-754 `f64` (`|x| <= 2^53`).
fn whole(x: f64) -> Option<i64> {
    (x.is_finite() && x.fract() == 0.0 && x.abs() <= 9_007_199_254_740_992.0).then_some(x as i64)
}

/// numpy's `minimum` and `maximum`: a NaN on either side is the answer.
fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

impl Node {
    fn eval(&self, bands: &[f64]) -> Option<f64> {
        Some(match self {
            Node::Num(v) => *v,
            // A pixel with fewer bands than the expression was parsed for has no value there.
            Node::Band(i) => return bands.get(*i).copied().filter(|v| !v.is_nan()),
            Node::Neg(a) => -a.eval(bands)?,
            Node::Bin(op, a, b) => {
                let (a, b) = (a.eval(bands)?, b.eval(bands)?);
                match op {
                    b'+' => a + b,
                    b'-' => a - b,
                    b'*' => a * b,
                    b'/' => a / b,
                    // numexpr's modulo takes the sign of the divisor: (-2) % 3 is 1.
                    b'%' => {
                        let r = a % b;
                        if r == 0.0 {
                            0.0_f64.copysign(b)
                        } else if r.is_sign_negative() != b.is_sign_negative() {
                            r + b
                        } else {
                            r
                        }
                    }
                    _ => a.powf(b),
                }
            }
            Node::Call(f, a) => f(a.eval(bands)?),
            Node::More(more) => return more.eval(bands),
        })
    }
}

impl More {
    /// [`Node::eval`] for what goes beyond arithmetic and the first functions: worked out
    /// apart, and never folded into that loop.
    #[inline(never)]
    fn eval(&self, bands: &[f64]) -> Option<f64> {
        Some(match self {
            More::FloorDiv(a, b) => (a.eval(bands)? / b.eval(bands)?).floor(),
            More::Call2(f, a, b) => f(a.eval(bands)?, b.eval(bands)?),
            More::Cmp(op, a, b) => {
                let (a, b) = (a.eval(bands)?, b.eval(bands)?);
                f64::from(u8::from(op.eval(a, b)))
            }
            More::Predicate(pred, a) => {
                let v = a.eval(bands).unwrap_or(f64::NAN);
                let holds = match pred {
                    Predicate::Finite => v.is_finite(),
                    Predicate::Nan => v.is_nan(),
                    Predicate::Inf => v.is_infinite(),
                };
                f64::from(u8::from(holds))
            }
            More::Bits(op, a, b) => match (whole(a.eval(bands)?), whole(b.eval(bands)?)) {
                (Some(a), Some(b)) => (match op {
                    BitOp::And => a & b,
                    BitOp::Or => a | b,
                    BitOp::Xor => a ^ b,
                }) as f64,
                _ => f64::NAN,
            },
            More::Shift(left, a, b) => match (whole(a.eval(bands)?), whole(b.eval(bands)?)) {
                (Some(a), Some(b)) if b >= 0 => {
                    if b >= 64 {
                        if *left || a >= 0 { 0.0 } else { -1.0 }
                    } else if *left {
                        a.wrapping_shl(b as u32) as f64
                    } else {
                        a.wrapping_shr(b as u32) as f64
                    }
                }
                _ => f64::NAN,
            },
            More::LogicalNot(a) => {
                let v = a.eval(bands)?;
                if v.is_nan() { v } else { 1.0 - v }
            }
            More::BitNotInt(a) => whole(a.eval(bands)?).map_or(f64::NAN, |v| !v as f64),
            More::Bit(x, k) => match (whole(x.eval(bands)?), whole(k.eval(bands)?)) {
                (Some(x), Some(k)) if (0..32).contains(&k) => {
                    f64::from(u8::from(((x >> k) & 1) != 0))
                }
                _ => f64::NAN,
            },
            More::In(x, vals) => {
                let xv = x.eval(bands)?;
                if xv.is_nan() {
                    f64::NAN
                } else if vals.iter().any(|v| v.eval(bands) == Some(xv)) {
                    1.0
                } else {
                    0.0
                }
            }
            More::Where(c, a, b) => {
                let c = c.eval(bands)?;
                if c.is_nan() {
                    f64::NAN
                } else if c != 0.0 {
                    a.eval(bands)?
                } else {
                    b.eval(bands)?
                }
            }
        })
    }
}

impl Program {
    /// Parse `expression` for a pixel of `bands` stacked bands.
    pub fn parse(expression: &str, bands: usize) -> Result<Self, String> {
        // An expression comes from a URL: its length, its results and its nesting are held
        // to what band math needs, so that none of them can be used against the server.
        if expression.len() > MAX_EXPRESSION_BYTES {
            return Err(format!("expression is longer than {MAX_EXPRESSION_BYTES} bytes"));
        }
        let mut parts = Vec::new();
        let mut extended = false;
        for part in expression.split(';').map(str::trim).filter(|p| !p.is_empty()) {
            if parts.len() == MAX_RESULTS {
                return Err(format!("expression has more than {MAX_RESULTS} results"));
            }
            let ast = parse_expr(part, ExprDialect::PointF64.parse_options())?;
            let mut lowerer = Lowerer {
                bands,
                extended: false,
                reads: Vec::new(),
            };
            let (node, kind) = lowerer.lower(&ast)?;
            extended |= lowerer.extended;
            parts.push((node, part.to_string(), lowerer.reads.into_boxed_slice(), kind));
        }
        if parts.is_empty() {
            return Err("Invalid expression ''".into());
        }
        Ok(Self { parts, extended })
    }

    /// Whether the expression is arithmetic and the first functions only (`sqrt`, `log`,
    /// `floor`...), whose type the shared typing of band math reads from the text.
    pub fn plain(&self) -> bool {
        !self.extended
    }

    /// The type of the results stacked, over bands of whole numbers, as numexpr and numpy
    /// give it: bools if every result is a comparison, doubles if any is, whole otherwise.
    pub fn kind(&self) -> Kind {
        self.parts
            .iter()
            .map(|(_, _, _, kind)| *kind)
            .max()
            .unwrap_or(Kind::Double)
    }

    /// How many values the expression gives.
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Result `part` for one pixel; a band with no value is NaN, and so is what uses it.
    ///
    /// # Division-by-zero / non-finite policy
    ///
    /// Where every band read is present and non-NaN (including infinite inputs) and the
    /// arithmetic produces a non-finite result (`1/0`, `-1/0`, `0/0`, `sqrt(-1)`), this
    /// evaluator intentionally applies NumPy's `nan_to_num` (`0/0` -> `0.0`, `+inf` -> `f64::MAX`,
    /// `-inf` -> `f64::MIN`) to preserve rio-tiler / TiTiler Differential Oracle parity. By
    /// contrast, tile rendering (`crate::expr_vm` and `common_expr_vm.wgsl`) returns `NaN` when
    /// `|denom| < 1e-12` so divide-by-zero pixels render as transparent/nodata.
    pub fn eval(&self, part: usize, bands: &[f64]) -> f64 {
        let (tree, _, reads, _) = &self.parts[part];
        let Some(v) = tree.eval(bands) else { return f64::NAN };
        if v.is_finite() {
            return v;
        }
        for &i in reads.iter() {
            match bands.get(i) {
                Some(band) if !band.is_nan() => {}
                _ => return f64::NAN,
            }
        }
        crate::band_math_nan_to_num_f64(v)
    }

    /// The text of each part, as it was written.
    pub fn sources(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().map(|(_, text, _, _)| text.as_str())
    }

    /// Each part with every `bN` replaced by that band's description.
    pub fn describe(&self, descriptions: &[String]) -> Vec<String> {
        self.parts
            .iter()
            .map(|(_, text, _, _)| describe(text, descriptions))
            .collect()
    }
}

/// Evaluate `expression` over one pixel. A band with no value makes every result that
/// touches it empty.
pub fn apply(
    expression: &str,
    values: &[Option<f64>],
    descriptions: &[String],
) -> Result<(Vec<Option<f64>>, Vec<String>), String> {
    let program = Program::parse(expression, values.len())?;
    let bands: Vec<f64> = values.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let out = (0..program.len())
        .map(|i| Some(program.eval(i, &bands)).filter(|v| v.is_finite()))
        .collect();
    Ok((out, program.describe(descriptions)))
}

/// `b3` (or `B3`, as rio-tiler takes it) -> `Some(2)`.
fn band_index(ident: &str) -> Option<usize> {
    let n: usize = ident.strip_prefix(['b', 'B'])?.parse().ok()?;
    n.checked_sub(1)
}

fn describe(part: &str, descriptions: &[String]) -> String {
    let bytes = part.as_bytes();
    let mut out = String::with_capacity(part.len() * 2);
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &part[start..i];
            match band_index(ident).and_then(|n| descriptions.get(n)) {
                Some(d) => out.push_str(d),
                None => out.push_str(ident),
            }
        } else {
            // Not an identifier start: copy one whole character.
            let ch = part[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// The longest expression taken, and the most `;`-separated results one may have.
pub const MAX_EXPRESSION_BYTES: usize = 4096;
pub const MAX_RESULTS: usize = 16;

struct Lowerer {
    bands: usize,
    extended: bool,
    reads: Vec<usize>,
}

impl Lowerer {
    /// Lower an AST node into `(node, kind)`.
    ///
    /// `kind == Kind::Bool` tracks boolean expressions during lowering (matching
    /// [`ResolvedCall::returns_bool`] in [`crate::expr_vm`]), resolving unary `~` to
    /// [`More::LogicalNot`] vs [`More::BitNotInt`] at compile time rather than walking the
    /// tree per pixel.
    fn lower(&mut self, expr: &Expr<'_>) -> Result<(Node, Kind), String> {
        match expr {
            Expr::Num {
                value, is_float, ..
            } => Ok((
                Node::Num(*value),
                if *is_float { Kind::Double } else { Kind::Whole },
            )),
            Expr::Ident(ident) => match band_index(ident).filter(|n| *n < self.bands) {
                Some(n) => {
                    push_unique(&mut self.reads, n);
                    Ok((Node::Band(n), Kind::Whole))
                }
                None => Err(format!("Invalid band/asset name '{ident}'")),
            },
            Expr::Unary { op, expr } => {
                let (inner, k) = self.lower(expr)?;
                match op {
                    UnaryOp::Neg => Ok((Node::Neg(Box::new(inner)), k.max(Kind::Whole))),
                    UnaryOp::Not => {
                        self.extended = true;
                        let more = if k == Kind::Bool {
                            More::LogicalNot(inner)
                        } else {
                            More::BitNotInt(inner)
                        };
                        Ok((Node::More(Box::new(more)), k))
                    }
                }
            }
            Expr::Binary { op, lhs, rhs } => {
                let (l, lk) = self.lower(lhs)?;
                let (r, rk) = self.lower(rhs)?;
                let jk = lk.max(rk);
                let plain = match op {
                    BinaryOp::Add => Some((b'+', jk.max(Kind::Whole))),
                    BinaryOp::Sub => Some((b'-', jk.max(Kind::Whole))),
                    BinaryOp::Mul => Some((b'*', jk.max(Kind::Whole))),
                    BinaryOp::Div => Some((b'/', Kind::Double)),
                    BinaryOp::Mod => Some((b'%', jk.max(Kind::Whole))),
                    BinaryOp::Pow => Some((b'^', jk.max(Kind::Whole))),
                    _ => None,
                };
                if let Some((sym, kind)) = plain {
                    return Ok((Node::Bin(sym, Box::new(l), Box::new(r)), kind));
                }
                if matches!(op, BinaryOp::BitAnd) {
                    return Ok(lower_pilot_binary(
                        ResolvedCall::BitAnd,
                        l,
                        lk,
                        r,
                        rk,
                        &mut self.extended,
                    ));
                }
                self.extended = true;
                let (more, kind) = match op {
                    BinaryOp::FloorDiv => (More::FloorDiv(l, r), jk.max(Kind::Whole)),
                    BinaryOp::BitOr => (More::Bits(BitOp::Or, l, r), jk),
                    BinaryOp::Shl => (More::Shift(true, l, r), jk.max(Kind::Whole)),
                    BinaryOp::Shr => (More::Shift(false, l, r), jk.max(Kind::Whole)),
                    _ => unreachable!(),
                };
                Ok((Node::More(Box::new(more)), kind))
            }
            Expr::Cmp { op, lhs, rhs } => {
                let (l, _) = self.lower(lhs)?;
                let (r, _) = self.lower(rhs)?;
                self.extended = true;
                Ok((Node::More(Box::new(More::Cmp(*op, l, r))), Kind::Bool))
            }
            Expr::Call { name, args } => self.lower_call(name, args),
        }
    }

    fn lower_call(&mut self, ident: &str, raw_args: &[Expr<'_>]) -> Result<(Node, Kind), String> {
        let resolved = ExprDialect::PointF64.resolve_call(ident, raw_args.len())?;
        let mut args = Vec::with_capacity(raw_args.len());
        let mut kinds = [Kind::Double; 3];
        let mut arg_bools = [false; 3];
        for (i, a) in raw_args.iter().enumerate() {
            let (node, kind) = self.lower(a)?;
            args.push(node);
            if i < kinds.len() {
                kinds[i] = kind;
                arg_bools[i] = kind == Kind::Bool;
            }
        }

        if let Some((node, kind)) =
            lower_pilot_call(resolved, &mut args, &kinds, &mut self.extended)
        {
            debug_assert_eq!(
                kind == Kind::Bool,
                resolved.returns_bool(&arg_bools[..raw_args.len().min(3)])
            );
            return Ok((node, kind));
        }

        type UnaryFn = fn(f64) -> f64;
        let unary: Option<(UnaryFn, bool)> = match resolved {
            // Plain unary functions (every expression reader has always taken these).
            ResolvedCall::Abs => Some((f64::abs, false)),
            ResolvedCall::Exp => Some((f64::exp, false)),
            ResolvedCall::Ln => Some((f64::ln, false)),
            ResolvedCall::Log10 => Some((f64::log10, false)),
            ResolvedCall::Sin => Some((f64::sin, false)),
            ResolvedCall::Cos => Some((f64::cos, false)),
            ResolvedCall::Tan => Some((f64::tan, false)),
            ResolvedCall::Arcsin => Some((f64::asin, false)),
            ResolvedCall::Arccos => Some((f64::acos, false)),
            ResolvedCall::Arctan => Some((f64::atan, false)),
            ResolvedCall::Floor => Some((f64::floor, false)),
            ResolvedCall::Ceil => Some((f64::ceil, false)),
            // Extended unary math functions.
            ResolvedCall::Log1p => Some((f64::ln_1p, true)),
            ResolvedCall::Expm1 => Some((f64::exp_m1, true)),
            ResolvedCall::Sinh => Some((f64::sinh, true)),
            ResolvedCall::Cosh => Some((f64::cosh, true)),
            ResolvedCall::Tanh => Some((f64::tanh, true)),
            ResolvedCall::Arcsinh => Some((f64::asinh, true)),
            ResolvedCall::Arccosh => Some((f64::acosh, true)),
            ResolvedCall::Arctanh => Some((f64::atanh, true)),
            // numpy rounds a half to the even neighbour.
            ResolvedCall::Round => Some((f64::round_ties_even, true)),
            ResolvedCall::Real => Some((|x| x, true)),
            // One where the argument has a value; nowhere, as everything, where it has none.
            ResolvedCall::OnesLike => Some((|x| if x.is_nan() { x } else { 1.0 }, true)),
            _ => None,
        };
        let (node, kind) = if let Some((function, is_extended)) = unary {
            self.extended |= is_extended;
            let arg = args.pop().unwrap_or(Node::Num(f64::NAN));
            (Node::Call(function, Box::new(arg)), Kind::Double)
        } else {
            self.extended = true;
            let (more, kind) = match resolved {
                ResolvedCall::IsFinite | ResolvedCall::IsNan | ResolvedCall::IsInf => {
                    let pred = match resolved {
                        ResolvedCall::IsFinite => Predicate::Finite,
                        ResolvedCall::IsNan => Predicate::Nan,
                        _ => Predicate::Inf,
                    };
                    let arg = args.pop().unwrap_or(Node::Num(f64::NAN));
                    (More::Predicate(pred, arg), Kind::Bool)
                }
                ResolvedCall::Fmod
                | ResolvedCall::Minimum
                | ResolvedCall::Maximum => {
                    let function: fn(f64, f64) -> f64 = match resolved {
                        ResolvedCall::Fmod => |a, b| a % b,
                        ResolvedCall::Minimum => minimum,
                        _ => maximum,
                    };
                    let b = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let a = args.pop().unwrap_or(Node::Num(f64::NAN));
                    (More::Call2(function, a, b), Kind::Double)
                }
                ResolvedCall::Where => {
                    let b = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let a = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let c = args.pop().unwrap_or(Node::Num(f64::NAN));
                    (More::Where(c, a, b), kinds[1].max(kinds[2]))
                }
                ResolvedCall::In(_) => {
                    let x = args.remove(0);
                    (More::In(x, args.into_boxed_slice()), Kind::Bool)
                }
                ResolvedCall::BitOr
                | ResolvedCall::BitXor
                | ResolvedCall::Shl
                | ResolvedCall::Shr
                | ResolvedCall::Bit => {
                    let jk = kinds[0].max(kinds[1]);
                    let b = args.pop().unwrap_or(Node::Num(f64::NAN));
                    let a = args.pop().unwrap_or(Node::Num(f64::NAN));
                    match resolved {
                        ResolvedCall::BitOr => (More::Bits(BitOp::Or, a, b), jk),
                        ResolvedCall::BitXor => (More::Bits(BitOp::Xor, a, b), jk),
                        ResolvedCall::Shl => (More::Shift(true, a, b), jk.max(Kind::Whole)),
                        ResolvedCall::Shr => (More::Shift(false, a, b), jk.max(Kind::Whole)),
                        _ => (More::Bit(a, b), Kind::Bool),
                    }
                }
                ResolvedCall::BitNotInt => {
                    let arg = args.pop().unwrap_or(Node::Num(f64::NAN));
                    (More::BitNotInt(arg), kinds[0].max(Kind::Whole))
                }
                _ => unreachable!("rejected by ExprDialect::PointF64::resolve_call"),
            };
            (Node::More(Box::new(more)), kind)
        };
        debug_assert_eq!(
            kind == Kind::Bool,
            resolved.returns_bool(&arg_bools[..raw_args.len().min(3)])
        );
        Ok((node, kind))
    }
}

macro_rules! pilot_point_kind {
    (AlwaysDouble, $kinds:ident) => {
        Kind::Double
    };
    (JoinOperands, $kinds:ident) => {
        $kinds[0].max($kinds[1])
    };
}

macro_rules! pilot_point_node {
    (UnaryFn($func:path), $args:ident) => {{
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::Call($func, Box::new(a))
    }};
    (BinaryFn($func:path), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Call2($func, a, b)))
    }};
    (BitOp($bit_op:ident), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Bits(BitOp::$bit_op, a, b)))
    }};
}

macro_rules! pilot_point_binary_arm {
    (UnaryFn($func:path), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {
        unreachable!("unary pilot op cannot be lowered as binary")
    };
    (BinaryFn($func:path), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Call2($func, $a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
    (BitOp($bit_op:ident), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Bits(BitOp::$bit_op, $a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
}

macro_rules! define_pilot_point_lowering {
    (
        $($variant:ident: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:ident, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        fn lower_pilot_call(
            resolved: ResolvedCall,
            args: &mut Vec<Node>,
            kinds: &[Kind; 3],
            extended: &mut bool,
        ) -> Option<(Node, Kind)> {
            match resolved {
                $(
                    ResolvedCall::$variant => {
                        *extended |= !$point_plain;
                        let node = pilot_point_node!($point_kind($($point_arg)*), args);
                        let kind = pilot_point_kind!($result_kind, kinds);
                        Some((node, kind))
                    }
                )*
                _ => None,
            }
        }

        fn lower_pilot_binary(
            resolved: ResolvedCall,
            a: Node,
            lk: Kind,
            b: Node,
            rk: Kind,
            extended: &mut bool,
        ) -> (Node, Kind) {
            let kinds = [lk, rk, Kind::Double];
            match resolved {
                $(
                    ResolvedCall::$variant => pilot_point_binary_arm!(
                        $point_kind($($point_arg)*),
                        $point_plain,
                        $result_kind,
                        a,
                        b,
                        kinds,
                        extended
                    ),
                )*
                _ => unreachable!("non-pilot op passed to lower_pilot_binary"),
            }
        }
    };
}

crate::expr_ops::with_pilot_expr_ops!(define_pilot_point_lowering);

#[cfg(test)]
mod tests {
    use super::*;

    fn run(expr: &str, values: &[Option<f64>]) -> Result<(Vec<Option<f64>>, Vec<String>), String> {
        let names: Vec<String> = ["red_b1", "nir_b1", "blue_b1"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        apply(expr, values, &names[..values.len().min(3)])
    }

    #[test]
    fn large_modulo_and_arithmetic_nan_comparisons() {
        assert_eq!(run("b1%3", &[Some(1e16)]).unwrap().0, [Some(1.0)]);
        let expr = "where(sqrt(b1)>0,7,9);sqrt(b1)!=0";
        assert_eq!(run(expr, &[Some(-1.0)]).unwrap().0, [Some(9.0), Some(1.0)]);
        assert_eq!(run(expr, &[None]).unwrap().0, [None, None]);
        assert_eq!(run("where(b1>0,7,b2)", &[Some(1.0), None]).unwrap().0, [Some(7.0)]);
    }

    #[test]
    fn band_math_matches_titiler() {
        // Values and descriptions titiler-pgstac returned for red=1060, nir=2386.
        let v = [Some(1060.0), Some(2386.0)];
        let (out, names) = run("(b2-b1)/(b2+b1)", &v).unwrap();
        assert_eq!(out, [Some(0.3847939640162507)]);
        assert_eq!(names, ["(nir_b1-red_b1)/(nir_b1+red_b1)"]);
        let (out, names) = run("b1+b2;b2-b1", &v).unwrap();
        assert_eq!(out, [Some(3446.0), Some(1326.0)]);
        assert_eq!(names, ["red_b1+nir_b1", "nir_b1-red_b1"]);
        assert_eq!(run("b1*2", &v).unwrap().0, [Some(2120.0)]);
    }

    #[test]
    fn whole_numbers_as_numexpr_types_them() {
        // Read from numexpr itself, over uint16 bands.
        let kind = |e: &str| Program::parse(e, 2).unwrap().kind();
        for e in [
            "b1*2",
            "b1+b2;b2-b1",
            "-b1",
            "b1%3",
            "b1//2",
            "b1**2",
            "where(b1>5,b1,0)",
            "where(b1>1.5,b1,0)",
            "b1&3",
            "b1>5;b1*2",
        ] {
            assert_eq!(kind(e), Kind::Whole, "{e}");
        }
        for e in [
            "b1/1",
            "abs(b1)",
            "b1*2.0",
            "b1*1e1",
            ".5*b1",
            "minimum(b1,b2)",
            "b1*2;b1/2",
            "where(b1>5,b1,0.5)",
        ] {
            assert_eq!(kind(e), Kind::Double, "{e}");
        }
        for e in ["b1>5", "(b1>5)&(b2<3)", "~(b1>5);b2==1"] {
            assert_eq!(kind(e), Kind::Bool, "{e}");
        }
    }

    #[test]
    fn precedence_functions_and_numbers() {
        let v = [Some(2.0), Some(3.0), Some(4.0)];
        let one = |e: &str| run(e, &v).unwrap().0[0].unwrap();
        assert_eq!(one("b1 + b2 * b3"), 14.0);
        assert_eq!(one("-b1 ** 2"), -4.0);
        assert_eq!(one("b1 ** b2 ** 2"), 512.0);
        assert_eq!(one("(b1 + b2) * -b3"), -20.0);
        assert_eq!(one("sqrt(b3) + abs(-b1) + 1e1 + .5"), 14.5);
        assert_eq!(one("b3 % b2"), 1.0);
        // As numexpr: the sign of the divisor.
        assert_eq!(one("(-b2) % b3"), 1.0);
        assert_eq!(one("b2 % (-b3)"), -1.0);
        // b10 is not b1 followed by a zero.
        assert_eq!(run("b10", &v).unwrap_err(), "Invalid band/asset name 'b10'");
    }

    #[test]
    fn numexpr_beyond_arithmetic() {
        // Values titiler-pgstac returned for a pixel of 77, 81 (visual_b1, visual_b2).
        let v = [Some(77.0), Some(81.0)];
        let one = |e: &str| run(e, &v).unwrap().0[0].unwrap();
        assert_eq!(one("b1>=b2"), 0.0);
        assert_eq!(one("b1!=b2"), 1.0);
        assert_eq!(one("~(b1>100)"), 1.0);
        assert_eq!(one("(b1>1)&(b2<9000)"), 1.0);
        assert_eq!(one("b1//7"), 11.0);
        assert_eq!(one("round(b1/7)"), 11.0);
        assert_eq!(one("log1p(b1)"), 4.356708826689592);
        assert_eq!(one("where(b1>b2,b1,b2)"), 81.0);
        assert_eq!(one("arctan2(b1,b2)"), 0.7600871142546);
        assert_eq!(one("minimum(b1,b2)"), 77.0);
        assert_eq!(one("fmod(b1,7)"), 0.0);
        assert_eq!(one("B1+B2"), 158.0);
        assert_eq!(one("ones_like(b1)"), 1.0);
        // Bits over whole numbers, as numexpr's integers.
        assert_eq!(one("b1&b2"), f64::from(77 & 81));
        assert_eq!(one("b1|b2"), f64::from(77 | 81));
        assert_eq!(one("~b1"), -78.0);
        // numpy rounds a half to the even neighbour.
        assert_eq!(one("round(2.5)+b1*0"), 2.0);
        // A comparison binds looser than `|`, so this is `b1 > (100|b2) > 5`: a chain, which
        // numexpr fails on too.
        assert!(run("b1>100|b2>5", &v).is_err());
        assert!(run("b1<b2<3", &v).is_err());
        assert_eq!(one("(b1>100)|(b2>5)"), 1.0);
        assert!(run("where(b1,b2)", &v).unwrap_err().contains("takes 3 arguments"));
        assert!(run("minimum(b1)", &v).unwrap_err().contains("takes 2 arguments"));
        assert!(run("f(b1,b2,b1,b2)", &v).unwrap_err().contains("at most three"));
        // Bit shifts over whole numbers (`<<` and `>>`), with precedence between `&` and `+`.
        assert_eq!(one("b1<<2"), f64::from(77 << 2));
        assert_eq!(one("b1>>2"), f64::from(77 >> 2));
        assert_eq!(one("b1<<0"), 77.0);
        assert_eq!(one("b1<<2>>1"), f64::from((77 << 2) >> 1));
        assert_eq!(one("1+2<<1"), 6.0);
        assert_eq!(one("b1&(3<<2)"), f64::from(77 & (3 << 2)));
        assert_eq!(one("b1&3<<2"), f64::from(77 & (3 << 2)));
        assert_eq!(one("b1<<1<1000"), 1.0);
        assert_eq!(one("b1<1<<7"), 1.0);
        assert_eq!(one("b1<<1<=154"), 1.0);
        assert_eq!(one("~(b1<<1)"), f64::from(!(77 << 1)));
        assert_eq!(one("(b1>0)<<1"), 2.0);
        assert_eq!(one("b1<<64"), 0.0);
        assert_eq!(one("b1>>64"), 0.0);
        assert_eq!(one("(-b1)>>64"), -1.0);
        // Negative / fractional shift count produces NaN -> 0.0 via nan_to_num when all bands are present.
        assert_eq!(one("b1<<(-1)"), 0.0);
        assert_eq!(one("b1<<1.5"), 0.0);
        assert!(Program::parse("b1<<2", 2).unwrap().kind() == Kind::Whole);
        assert_eq!(Program::parse("(b1>0)<<1", 2).unwrap().kind(), Kind::Whole);
        assert!(!Program::parse("b1<<2", 2).unwrap().plain());
        // Functional bitwise aliases, bit(x, k), and in(x, v1..v16) QA helpers.
        let qa = [Some(21824.0), Some(21832.0), Some(9.0)];
        let one_qa =
            |e: &str| apply(e, &qa, &["qa".into(), "qa2".into(), "scl".into()]).unwrap().0[0];
        assert_eq!(one_qa("bitand(b1, 24) == 0"), Some(1.0));
        assert_eq!(one_qa("bitand(b2, 24) == 0"), Some(0.0));
        assert_eq!(one_qa("bitor(8, 4)"), Some(12.0));
        assert_eq!(one_qa("xor(10, 12)"), Some(6.0));
        assert_eq!(one_qa("bitxor(b1, b2)"), Some(f64::from(21824 ^ 21832)));
        assert_eq!(one_qa("bitnot(8)"), Some(-9.0));
        assert_eq!(one_qa("shl(3, 4)"), Some(48.0));
        assert_eq!(one_qa("shr(b1, 8) & 3"), Some(1.0));
        assert_eq!(one_qa("~bit(b1, 3)"), Some(1.0));
        assert_eq!(one_qa("~bit(b2, 3)"), Some(0.0));
        assert_eq!(one_qa("in(b3, 1, 2, 3, 8, 9, 10)"), Some(1.0));
        assert_eq!(one_qa("~in(b3, 3, 8, 9, 10)"), Some(0.0));
        assert_eq!(
            one_qa("in(b3, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17)"),
            Some(0.0)
        );
        assert_eq!(Program::parse("bit(b1, 3)", 2).unwrap().kind(), Kind::Bool);
        assert_eq!(
            Program::parse("in(b1, 3, 8, 9)", 2).unwrap().kind(),
            Kind::Bool
        );
        assert_eq!(
            Program::parse("bitand(b1, 24)", 2).unwrap().kind(),
            Kind::Whole
        );
        assert_eq!(
            Program::parse("bitnot(b1)", 2).unwrap().kind(),
            Kind::Whole
        );
        // A band with no value is no value through all of it.
        assert_eq!(
            run("where(b1>0,1,0);~(b1>0)", &[None, Some(1.0)]).unwrap().0,
            [None, None]
        );
        // Who reads what: plain arithmetic, or more.
        assert!(Program::parse("(b2-b1)/(b2+b1)*sqrt(b1)", 2).unwrap().plain());
        for e in [
            "b1>1",
            "b1//2",
            "~b1",
            "where(b1>1,b1,0)",
            "log1p(b1)",
            "b1&b2",
            "minimum(b1,b2)",
        ] {
            assert!(!Program::parse(e, 2).unwrap().plain(), "{e}");
        }
        assert_eq!(run("B1+b2", &v).unwrap().1, ["red_b1+nir_b1"]);
    }

    #[test]
    fn empty_bands_and_bad_input() {
        // A band with no value empties the results that use it, and only those.
        let (out, _) = run("b1+b2;b2*2", &[None, Some(3.0)]).unwrap();
        assert_eq!(out, [None, Some(6.0)]);
        // Arithmetic with no answer is a number all the same, as numpy's nan_to_num makes it.
        assert_eq!(run("b1/b2", &[Some(1.0), Some(0.0)]).unwrap().0, [Some(f64::MAX)]);
        assert_eq!(
            run("-b1/b2;b2/b2;sqrt(b2-b1)", &[Some(1.0), Some(0.0)])
                .unwrap()
                .0,
            [Some(f64::MIN), Some(0.0), Some(0.0)]
        );
        // Not where a band it reads has no value, whatever the other bands hold.
        assert_eq!(
            run("b1/b2;b3/b3", &[None, Some(0.0), Some(0.0)]).unwrap().0,
            [None, Some(0.0)]
        );
        assert_eq!(
            run("nir-red", &[Some(1.0)]).unwrap_err(),
            "Invalid band/asset name 'nir'"
        );
        assert!(run("b1 +", &[Some(1.0)]).is_err());
        assert!(run("(b1", &[Some(1.0)]).is_err());
        assert!(run("b1 b1", &[Some(1.0)]).is_err());
        assert!(run("where(b1)", &[Some(1.0)]).is_err());
        assert!(run(";", &[Some(1.0)]).is_err());
    }

    #[test]
    fn round_uses_ties_to_even() {
        for (input, expected) in [
            (-2.5, -2.0),
            (-1.5, -2.0),
            (0.5, 0.0),
            (1.5, 2.0),
            (2.5, 2.0),
        ] {
            let (out, _) = run("round(b1)", &[Some(input)]).unwrap();
            assert_eq!(
                out,
                vec![Some(expected)],
                "point_expr round({input}) expected {expected}"
            );
        }
    }

    #[test]
    fn logical_not_over_predicates_and_boolean_where() {
        // Issue #1184: `~` over isnan/isfinite/isinf and boolean where() must be logical NOT,
        // matching the tile VM instead of returning bitwise integer NOT (!1 = -2, !0 = -1).
        let valid = [Some(5.0), Some(2.0)];
        let one_valid = |e: &str| run(e, &valid).unwrap().0[0];
        assert_eq!(one_valid("where(~isfinite(b1),0,b1)"), Some(5.0));
        assert_eq!(one_valid("~isnan(b1)"), Some(1.0));
        assert_eq!(one_valid("~(b1>3)"), Some(0.0));
        assert_eq!(one_valid("~isfinite(b1)"), Some(0.0));
        assert_eq!(one_valid("~isinf(b1)"), Some(1.0));
        assert_eq!(one_valid("~~isfinite(b1)"), Some(1.0));
        assert_eq!(one_valid("~(isnan(b1)|isinf(b1))"), Some(1.0));
        assert_eq!(one_valid("~(isfinite(b1)&(b1>3))"), Some(0.0));
        assert_eq!(one_valid("~where(b1>3,isfinite(b2),isnan(b2))"), Some(0.0));
        assert_eq!(one_valid("~where(b1>10,isfinite(b2),isnan(b2))"), Some(1.0));
        // Numeric `where` remains bitwise NOT.
        assert_eq!(one_valid("~where(b1>3,b1,b2)"), Some(-6.0));
        assert_eq!(one_valid("~where(b1>3,isfinite(b2),0)"), Some(-2.0));

        // NaN (missing) band: predicates still return finite 0/1 and `~` inverts logically.
        let missing = [None, Some(2.0)];
        let one_missing = |e: &str| run(e, &missing).unwrap().0[0];
        assert_eq!(one_missing("where(~isfinite(b1),0,b1)"), Some(0.0));
        assert_eq!(one_missing("~isnan(b1)"), Some(0.0));
        assert_eq!(one_missing("~isfinite(b1)"), Some(1.0));
        assert_eq!(one_missing("~isinf(b1)"), Some(1.0));

        // Non-finite (+/-inf) band evaluated directly via Program::eval.
        let prog = Program::parse("~isfinite(b1);~isnan(b1);~isinf(b1);where(~isfinite(b1),0,b1)", 1)
            .unwrap();
        assert_eq!(prog.eval(0, &[f64::INFINITY]), 1.0);
        assert_eq!(prog.eval(1, &[f64::INFINITY]), 1.0);
        assert_eq!(prog.eval(2, &[f64::INFINITY]), 0.0);
        assert_eq!(prog.eval(3, &[f64::NEG_INFINITY]), 0.0);

        // Predicates and boolean `where` have Kind::Bool.
        for e in [
            "isfinite(b1)",
            "isnan(b1)",
            "isinf(b1)",
            "~isnan(b1)",
            "~isfinite(b1)",
            "~isinf(b1)",
            "where(b1>0,isfinite(b1),isnan(b2))",
            "~where(b1>0,isfinite(b1),isnan(b2))",
        ] {
            assert_eq!(Program::parse(e, 2).unwrap().kind(), Kind::Bool, "{e}");
        }
    }

    #[test]
    fn case_insensitive_functions_preserve_sources_and_describe() {
        let v = [Some(16.0), Some(81.0)];
        let (out, names) = run("sQrT(B1);MINIMUM(b1, b2);WhErE(B1 < B2, B1, B2)", &v).unwrap();
        assert_eq!(out, [Some(4.0), Some(16.0), Some(16.0)]);
        assert_eq!(
            names,
            [
                "sQrT(red_b1)",
                "MINIMUM(red_b1, nir_b1)",
                "WhErE(red_b1 < nir_b1, red_b1, nir_b1)",
            ]
        );

        let prog = Program::parse("sQrT(B1);MINIMUM(b1, b2)", 2).unwrap();
        let srcs: Vec<&str> = prog.sources().collect();
        assert_eq!(srcs, ["sQrT(B1)", "MINIMUM(b1, b2)"]);
        assert_eq!(prog.kind(), Kind::Double);

        // Mixed-case predicates and logical NOT resolve identically to lowercase.
        assert_eq!(run("~ISNAN(B1);ISFINITE(b1)", &v).unwrap().0, [Some(1.0), Some(1.0)]);
        assert_eq!(Program::parse("~ISNAN(B1)", 2).unwrap().kind(), Kind::Bool);

        // Mixed-case spatial operators are still rejected with the spatial diagnostic.
        assert!(
            run("FOCAL_MAX(b1, 2)", &v)
                .unwrap_err()
                .contains("spatial operator")
        );
        assert!(
            run("Grad(B1)", &v)
                .unwrap_err()
                .contains("spatial operator")
        );
    }
}
