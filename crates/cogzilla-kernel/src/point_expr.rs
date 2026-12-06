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
                if matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::Shl | BinaryOp::Shr) {
                    let resolved = match op {
                        BinaryOp::BitAnd => ResolvedCall::BitAnd,
                        BinaryOp::BitOr => ResolvedCall::BitOr,
                        BinaryOp::Shl => ResolvedCall::Shl,
                        BinaryOp::Shr => ResolvedCall::Shr,
                        _ => unreachable!(),
                    };
                    return Ok(lower_pilot_binary(resolved, l, lk, r, rk, &mut self.extended));
                }
                self.extended = true;
                let (more, kind) = match op {
                    BinaryOp::FloorDiv => (More::FloorDiv(l, r), jk.max(Kind::Whole)),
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
            // PointF64-only extended unary math functions.
            ResolvedCall::Arcsinh => Some((f64::asinh, true)),
            ResolvedCall::Arccosh => Some((f64::acosh, true)),
            ResolvedCall::Arctanh => Some((f64::atanh, true)),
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
    (AlwaysBool, $kinds:ident) => {
        Kind::Bool
    };
    (JoinWhole, $kinds:ident) => {
        $kinds[0].max($kinds[1]).max(Kind::Whole)
    };
    (JoinWhole1, $kinds:ident) => {
        $kinds[0].max(Kind::Whole)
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
    (BitNotInt(), $args:ident) => {{
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::BitNotInt(a)))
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
    (Shift($is_left:literal), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Shift($is_left, a, b)))
    }};
    (Bit(), $args:ident) => {{
        let b = $args.pop().unwrap_or(Node::Num(f64::NAN));
        let a = $args.pop().unwrap_or(Node::Num(f64::NAN));
        Node::More(Box::new(More::Bit(a, b)))
    }};
}

macro_rules! pilot_point_binary_arm {
    (UnaryFn($func:path), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {
        unreachable!("unary pilot op cannot be lowered as binary")
    };
    (BitNotInt(), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {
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
    (Shift($is_left:literal), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Shift($is_left, $a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
    (Bit(), $point_plain:literal, $result_kind:ident, $a:ident, $b:ident, $kinds:ident, $extended:ident) => {{
        *$extended |= !$point_plain;
        (
            Node::More(Box::new(More::Bit($a, $b))),
            pilot_point_kind!($result_kind, $kinds),
        )
    }};
}

macro_rules! define_pilot_point_lowering {
    (
        $($variant:ident: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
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
mod tests;
