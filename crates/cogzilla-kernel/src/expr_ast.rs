//! Canonical tokenizer, recursive-descent parser, and AST for cogzilla's
//! TiTiler / numexpr band-math expression language.
//!
//! Both evaluators in `cogzilla-kernel` consume this single front-end:
//! - [`crate::expr_vm::ExprProgram`] lowers [`Expr`] to flat `f32` stack-VM bytecode
//!   (and optional spatial focal/gradient stages) for tile rendering and GPU execution.
//! - [`crate::point_expr::Program`] lowers [`Expr`] to a double-precision (`f64`)
//!   numexpr-compatible evaluator for point/statistics/quality queries.
//!
//! Operator precedence (lowest to highest), matching Python / numexpr:
//! 1. Comparison (non-chaining): `<`, `<=`, `>`, `>=`, `==`, `!=`
//! 2. Bitwise OR: `|`
//! 3. Bitwise AND: `&`
//! 4. Bit shifts: `<<`, `>>`
//! 5. Additive: `+`, `-`
//! 6. Multiplicative: `*`, `/`, `//`, `%`
//! 7. Unary prefix: `-`, `+`, `~`
//! 8. Exponentiation (right-associative, binds tighter than unary on RHS): `**` (and `^` when enabled)
//! 9. Primary: numeric literals, `(expr)`, identifiers (`b1..bn`, `nan`), function calls `f(a, ...)`

/// Maximum expression nesting depth accepted by the canonical parser.
pub const MAX_PARSE_DEPTH: usize = 64;

/// Maximum distinct bands / multi-band reduction arguments (`median`, `std`, `var`).
pub const MAX_EXPR_BANDS: usize = 16;

/// Execution dialect for the canonical expression front-end.
///
/// Both evaluators in `cogzilla-kernel` share the [`Expr`] AST and [`ExprDialect::resolve_call`]
/// function table, while differing in explicit, documented ways:
/// - [`ExprDialect::TileF32`] (`crate::expr_vm::ExprProgram` / WGSL): `f32` evaluation,
///   `^` exponentiation alias, `|denom| < 1e-12` -> `NaN`, 32-bit bitwise/shift widths,
///   and tile-only spatial/reduction functions.
/// - [`ExprDialect::PointF64`] (`crate::point_expr::Program`): `f64` numexpr evaluation,
///   no `^` alias, IEEE-754 division + NumPy `nan_to_num`, 64-bit integer shifts
///   (`1 << 32 == 2^32`), and numexpr-only functions (`fmod`, `arcsinh`, `arccosh`,
///   `arctanh`, `real`, `ones_like`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExprDialect {
    /// Strict numexpr `f64` evaluator (`crate::point_expr::Program`).
    PointF64,
    /// Tile rendering `f32` stack-VM evaluator (`crate::expr_vm::ExprProgram`).
    TileF32,
}

impl ExprDialect {
    /// Canonical parser options for this dialect.
    pub const fn parse_options(self) -> ParseOptions {
        match self {
            Self::PointF64 => ParseOptions::point_expr(),
            Self::TileF32 => ParseOptions::expr_vm(),
        }
    }

    /// Whether this dialect accepts the bare `nan` identifier literal.
    pub const fn allows_nan_literal(self) -> bool {
        match self {
            Self::PointF64 => false,
            Self::TileF32 => true,
        }
    }

    /// Resolve a function call `name` (ASCII case-insensitively) and `arity` for this dialect.
    pub fn resolve_call(self, name: &str, arity: usize) -> Result<ResolvedCall, String> {
        let lower = name.to_ascii_lowercase();

        // Spatial neighborhood operators: TileF32-only, explicit diagnostic in PointF64.
        if let Some((spatial, has_radius)) = match lower.as_str() {
            "focal_max" => Some((ResolvedCall::FocalMax, true)),
            "focal_min" => Some((ResolvedCall::FocalMin, true)),
            "focal_mean" => Some((ResolvedCall::FocalMean, true)),
            "focal_std" => Some((ResolvedCall::FocalStd, true)),
            "dx" => Some((ResolvedCall::Dx, false)),
            "dy" => Some((ResolvedCall::Dy, false)),
            "grad" => Some((ResolvedCall::Grad, false)),
            _ => None,
        } {
            return match self {
                Self::PointF64 => Err(format!(
                    "spatial operator '{name}' requires a 2D neighborhood and cannot be evaluated on point or profile queries"
                )),
                Self::TileF32 => {
                    if has_radius && arity != 2 {
                        Err(format!("'{lower}' requires 2 arguments (expr, radius)"))
                    } else if !has_radius && arity != 1 {
                        Err(format!("'{lower}' takes 1 argument (expr)"))
                    } else {
                        Ok(spatial)
                    }
                }
            };
        }

        if self == Self::PointF64 {
            if arity > 17 {
                return Err(format!("function '{name}' takes at most 17 arguments"));
            }
            if lower != "in" && arity > 3 {
                return Err(format!("function '{name}' takes at most three arguments"));
            }
        }

        // Variadic functions.
        match lower.as_str() {
            "in" => {
                return if (2..=17).contains(&arity) {
                    Ok(ResolvedCall::In((arity - 1) as u8))
                } else {
                    match self {
                        Self::PointF64 => Err("function 'in' takes 2 to 17 arguments".into()),
                        Self::TileF32 => {
                            Err(format!("unknown function '{lower}' with {arity} args"))
                        }
                    }
                };
            }
            "median" | "std" | "var" if self == Self::TileF32 => {
                if (1..=MAX_EXPR_BANDS).contains(&arity) {
                    let n = arity as u8;
                    return Ok(match lower.as_str() {
                        "median" => ResolvedCall::Median(n),
                        "std" => ResolvedCall::Std(n),
                        _ => ResolvedCall::Var(n),
                    });
                }
                return Err(format!("unknown function '{lower}' with {arity} args"));
            }
            _ => {}
        }

        // Fixed-arity functions (pilot ops derived from `expr_ops::with_pilot_expr_ops!`,
        // followed by remaining shared + dialect-specific ops).
        let fixed: Option<(ResolvedCall, usize)> = resolve_pilot_call(self, lower.as_str())
            .or_else(|| match lower.as_str() {
            // Shared unary
            "abs" => Some((ResolvedCall::Abs, 1)),
            "exp" => Some((ResolvedCall::Exp, 1)),
            "expm1" => Some((ResolvedCall::Expm1, 1)),
            "log" => Some((ResolvedCall::Ln, 1)),
            "log10" => Some((ResolvedCall::Log10, 1)),
            "log1p" => Some((ResolvedCall::Log1p, 1)),
            "sin" => Some((ResolvedCall::Sin, 1)),
            "cos" => Some((ResolvedCall::Cos, 1)),
            "tan" => Some((ResolvedCall::Tan, 1)),
            "arcsin" => Some((ResolvedCall::Arcsin, 1)),
            "arccos" => Some((ResolvedCall::Arccos, 1)),
            "arctan" => Some((ResolvedCall::Arctan, 1)),
            "sinh" => Some((ResolvedCall::Sinh, 1)),
            "cosh" => Some((ResolvedCall::Cosh, 1)),
            "tanh" => Some((ResolvedCall::Tanh, 1)),
            "floor" => Some((ResolvedCall::Floor, 1)),
            "ceil" => Some((ResolvedCall::Ceil, 1)),
            "round" => Some((ResolvedCall::Round, 1)),
            "isfinite" => Some((ResolvedCall::IsFinite, 1)),
            "isnan" => Some((ResolvedCall::IsNan, 1)),
            "isinf" => Some((ResolvedCall::IsInf, 1)),
            "bitnot" => Some((ResolvedCall::BitNotInt, 1)),
            // Shared binary
            "minimum" => Some((ResolvedCall::Minimum, 2)),
            "maximum" => Some((ResolvedCall::Maximum, 2)),
            "bitor" => Some((ResolvedCall::BitOr, 2)),
            "xor" | "bitxor" => Some((ResolvedCall::BitXor, 2)),
            "shl" => Some((ResolvedCall::Shl, 2)),
            "shr" => Some((ResolvedCall::Shr, 2)),
            "bit" => Some((ResolvedCall::Bit, 2)),
            // Shared ternary
            "where" => Some((ResolvedCall::Where, 3)),
            // TileF32-only functions & aliases
            "ln" if self == Self::TileF32 => Some((ResolvedCall::Ln, 1)),
            "log2" if self == Self::TileF32 => Some((ResolvedCall::Log2, 1)),
            "db" if self == Self::TileF32 => Some((ResolvedCall::Db, 1)),
            "sign" if self == Self::TileF32 => Some((ResolvedCall::Sign, 1)),
            "trunc" if self == Self::TileF32 => Some((ResolvedCall::Trunc, 1)),
            "asin" if self == Self::TileF32 => Some((ResolvedCall::Arcsin, 1)),
            "acos" if self == Self::TileF32 => Some((ResolvedCall::Arccos, 1)),
            "atan" if self == Self::TileF32 => Some((ResolvedCall::Arctan, 1)),
            "min" if self == Self::TileF32 => Some((ResolvedCall::Minimum, 2)),
            "max" if self == Self::TileF32 => Some((ResolvedCall::Maximum, 2)),
            "clip" if self == Self::TileF32 => Some((ResolvedCall::Clip, 3)),
            // PointF64-only numexpr functions
            "fmod" if self == Self::PointF64 => Some((ResolvedCall::Fmod, 2)),
            "arcsinh" if self == Self::PointF64 => Some((ResolvedCall::Arcsinh, 1)),
            "arccosh" if self == Self::PointF64 => Some((ResolvedCall::Arccosh, 1)),
            "arctanh" if self == Self::PointF64 => Some((ResolvedCall::Arctanh, 1)),
            "real" if self == Self::PointF64 => Some((ResolvedCall::Real, 1)),
            "ones_like" if self == Self::PointF64 => Some((ResolvedCall::OnesLike, 1)),
            _ => None,
        });

        match fixed {
            Some((call, expected)) if arity == expected => Ok(call),
            Some((_, expected)) => match self {
                Self::PointF64 => Err(format!(
                    "function '{name}' takes {expected} argument{}",
                    if expected == 1 { "" } else { "s" }
                )),
                Self::TileF32 => Err(format!("unknown function '{lower}' with {arity} args")),
            },
            None => match self {
                Self::PointF64 => Err(format!("function '{name}' is not supported in expressions")),
                Self::TileF32 => Err(format!("unknown function '{lower}' with {arity} args")),
            },
        }
    }
}

/// Canonical resolved function identity shared by [`crate::expr_vm`] and [`crate::point_expr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedCall {
    // --- Shared unary math ---
    Sqrt,
    Abs,
    Exp,
    Expm1,
    Ln,
    Log10,
    Log1p,
    Sin,
    Cos,
    Tan,
    Arcsin,
    Arccos,
    Arctan,
    Sinh,
    Cosh,
    Tanh,
    Floor,
    Ceil,
    Round,
    // --- Shared float predicates (boolean result) ---
    IsFinite,
    IsNan,
    IsInf,
    // --- Shared binary math ---
    Arctan2,
    Minimum,
    Maximum,
    // --- Shared conditional & bitwise / QA helpers ---
    Where,
    BitAnd,
    BitOr,
    BitXor,
    BitNotInt,
    Shl,
    Shr,
    Bit,
    /// `in(x, v1, ..., vN)`: payload is the candidate count `N` (`1..=16`).
    In(u8),
    // --- TileF32-only scalar & multi-band reductions ---
    Log2,
    Db,
    Sign,
    Trunc,
    Clip,
    Median(u8),
    Std(u8),
    Var(u8),
    // --- TileF32-only spatial neighborhood operators ---
    FocalMax,
    FocalMin,
    FocalMean,
    FocalStd,
    Dx,
    Dy,
    Grad,
    // --- PointF64-only numexpr functions ---
    Fmod,
    Arcsinh,
    Arccosh,
    Arctanh,
    Real,
    OnesLike,
}

impl ResolvedCall {
    /// Whether this call yields a boolean (`0.0` / `1.0`) result given whether its arguments
    /// are boolean. Shared by both lowerers so unary `~` resolves identically to logical NOT
    /// versus bitwise integer NOT in `expr_vm` and `point_expr`.
    pub const fn returns_bool(self, arg_bools: &[bool]) -> bool {
        if let Some(b) = pilot_returns_bool(self, arg_bools) {
            return b;
        }
        match self {
            Self::IsFinite | Self::IsNan | Self::IsInf | Self::Bit | Self::In(_) => true,
            Self::BitOr | Self::BitXor => {
                arg_bools.len() >= 2 && arg_bools[0] && arg_bools[1]
            }
            Self::Where => arg_bools.len() >= 3 && arg_bools[1] && arg_bools[2],
            _ => false,
        }
    }
}

macro_rules! pilot_result_kind_returns_bool {
    (AlwaysDouble, $arg_bools:ident) => {
        false
    };
    (JoinOperands, $arg_bools:ident) => {
        $arg_bools.len() >= 2 && $arg_bools[0] && $arg_bools[1]
    };
}

macro_rules! define_pilot_ast_bindings {
    (
        $($variant:ident: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:ident, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
    ) => {
        fn resolve_pilot_call(dialect: ExprDialect, lower: &str) -> Option<(ResolvedCall, usize)> {
            match lower {
                $(
                    $name => Some((ResolvedCall::$variant, crate::expr_ops::pilot_arity_count!($arity))),
                    $(
                        $alias if dialect == ExprDialect::TileF32 => {
                            Some((ResolvedCall::$variant, crate::expr_ops::pilot_arity_count!($arity)))
                        }
                    )*
                )*
                _ => None,
            }
        }

        const fn pilot_returns_bool(call: ResolvedCall, arg_bools: &[bool]) -> Option<bool> {
            match call {
                $(
                    ResolvedCall::$variant => {
                        Some(pilot_result_kind_returns_bool!($result_kind, arg_bools))
                    }
                )*
                _ => None,
            }
        }
    };
}

crate::expr_ops::with_pilot_expr_ops!(define_pilot_ast_bindings);

/// Dialect knobs for the canonical expression parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseOptions {
    /// Accept `^` as an exponentiation alias for `**` (TiTiler tile formula compat).
    pub allow_caret_pow: bool,
    /// Maximum recursion depth for nested parentheses, unary ops, calls, and right-assoc powers.
    pub max_depth: usize,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self::expr_vm()
    }
}

impl ParseOptions {
    /// Options for [`crate::expr_vm::ExprProgram`] (tile rendering VM).
    pub const fn expr_vm() -> Self {
        Self {
            allow_caret_pow: true,
            max_depth: MAX_PARSE_DEPTH,
        }
    }

    /// Options for [`crate::point_expr::Program`] (strict numexpr f64 evaluator).
    pub const fn point_expr() -> Self {
        Self {
            allow_caret_pow: false,
            max_depth: MAX_PARSE_DEPTH,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Token<'a> {
    Num {
        value: f64,
        is_float: bool,
        int_val: Option<u32>,
    },
    Ident(&'a str),
    Plus,
    Minus,
    Star,
    Slash,
    SlashSlash,
    Percent,
    Pow,
    Caret,
    Amp,
    Pipe,
    Tilde,
    LParen,
    RParen,
    Comma,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    BangEq,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    BitAnd,
    BitOr,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    /// Evaluate this comparison at the operands' native precision (caller handles NaN policy).
    #[inline(always)]
    pub(crate) fn eval<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
            Self::Eq => a == b,
            Self::Ne => a != b,
        }
    }
}

/// Insert `item` into `list` in first-seen order if not already present, returning its index.
#[inline]
pub(crate) fn push_unique<T: PartialEq>(list: &mut Vec<T>, item: T) -> usize {
    if let Some(idx) = list.iter().position(|x| *x == item) {
        idx
    } else {
        let idx = list.len();
        list.push(item);
        idx
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr<'a> {
    Num {
        value: f64,
        is_float: bool,
        int_val: Option<u32>,
    },
    Ident(&'a str),
    Unary {
        op: UnaryOp,
        expr: Box<Expr<'a>>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr<'a>>,
        rhs: Box<Expr<'a>>,
    },
    Cmp {
        op: CmpOp,
        lhs: Box<Expr<'a>>,
        rhs: Box<Expr<'a>>,
    },
    Call {
        name: &'a str,
        args: Vec<Expr<'a>>,
    },
}

/// Tokenize a single band-math expression (without `;` separators).
pub fn tokenize(s: &str) -> Result<Vec<Token<'_>>, String> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match c {
            b'+' => {
                out.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                if bytes.get(i + 1) == Some(&b'*') {
                    out.push(Token::Pow);
                    i += 2;
                } else {
                    out.push(Token::Star);
                    i += 1;
                }
            }
            b'/' => {
                if bytes.get(i + 1) == Some(&b'/') {
                    out.push(Token::SlashSlash);
                    i += 2;
                } else {
                    out.push(Token::Slash);
                    i += 1;
                }
            }
            b'%' => {
                out.push(Token::Percent);
                i += 1;
            }
            b'&' => {
                out.push(Token::Amp);
                i += 1;
            }
            b'|' => {
                out.push(Token::Pipe);
                i += 1;
            }
            b'~' => {
                out.push(Token::Tilde);
                i += 1;
            }
            b'^' => {
                out.push(Token::Caret);
                i += 1;
            }
            b'(' => {
                out.push(Token::LParen);
                i += 1;
            }
            b')' => {
                out.push(Token::RParen);
                i += 1;
            }
            b',' => {
                out.push(Token::Comma);
                i += 1;
            }
            b'<' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    out.push(Token::Le);
                    i += 2;
                } else if bytes.get(i + 1) == Some(&b'<') {
                    out.push(Token::Shl);
                    i += 2;
                } else {
                    out.push(Token::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    out.push(Token::Ge);
                    i += 2;
                } else if bytes.get(i + 1) == Some(&b'>') {
                    out.push(Token::Shr);
                    i += 2;
                } else {
                    out.push(Token::Gt);
                    i += 1;
                }
            }
            b'=' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    out.push(Token::EqEq);
                    i += 2;
                } else {
                    return Err("expected '==' in expression".to_string());
                }
            }
            b'!' => {
                if bytes.get(i + 1) == Some(&b'=') {
                    out.push(Token::BangEq);
                    i += 2;
                } else {
                    return Err("expected '!=' in expression".to_string());
                }
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                    i += 1;
                }
                if bytes.get(i).is_some_and(|b| matches!(b, b'e' | b'E')) {
                    let mark = i;
                    i += 1;
                    if bytes.get(i).is_some_and(|b| matches!(b, b'+' | b'-')) {
                        i += 1;
                    }
                    if bytes.get(i).is_some_and(u8::is_ascii_digit) {
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                    } else {
                        i = mark;
                    }
                }
                let tok_str = &s[start..i];
                let value = tok_str
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number '{tok_str}'"))?;
                let is_float = tok_str.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'));
                let int_val = if !is_float
                    && !tok_str.is_empty()
                    && tok_str.bytes().all(|b| b.is_ascii_digit())
                {
                    tok_str.parse::<u32>().ok()
                } else {
                    None
                };
                out.push(Token::Num {
                    value,
                    is_float,
                    int_val,
                });
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Token::Ident(&s[start..i]));
            }
            other => {
                let ch = s[i..].chars().next().unwrap_or(other as char);
                return Err(format!("unexpected character '{ch}' in expression"));
            }
        }
    }
    Ok(out)
}

/// Parse a single band-math expression into the canonical [`Expr`] AST.
pub fn parse_expr(input: &str, opts: ParseOptions) -> Result<Expr<'_>, String> {
    let tokens = tokenize(input)?;
    let mut parser = AstParser {
        tokens: &tokens,
        pos: 0,
        depth: 0,
        opts,
    };
    let expr = parser.parse_comparison()?;
    if parser.pos < parser.tokens.len() {
        return Err(format!(
            "unexpected trailing token at position {}",
            parser.pos
        ));
    }
    Ok(expr)
}

struct AstParser<'t, 'a> {
    tokens: &'t [Token<'a>],
    pos: usize,
    depth: usize,
    opts: ParseOptions,
}

impl<'a> AstParser<'_, 'a> {
    fn peek(&self) -> Option<Token<'a>> {
        self.tokens.get(self.pos).copied()
    }

    /// One comparison at most (non-chaining, matching Python numexpr): `a < b < c` is rejected.
    fn parse_comparison(&mut self) -> Result<Expr<'a>, String> {
        let lhs = self.parse_bitor()?;
        let op = match self.peek() {
            Some(Token::Lt) => CmpOp::Lt,
            Some(Token::Le) => CmpOp::Le,
            Some(Token::Gt) => CmpOp::Gt,
            Some(Token::Ge) => CmpOp::Ge,
            Some(Token::EqEq) => CmpOp::Eq,
            Some(Token::BangEq) => CmpOp::Ne,
            _ => return Ok(lhs),
        };
        self.pos += 1;
        let rhs = self.parse_bitor()?;
        Ok(Expr::Cmp {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        })
    }

    fn parse_bitor(&mut self) -> Result<Expr<'a>, String> {
        let mut lhs = self.parse_bitand()?;
        while matches!(self.peek(), Some(Token::Pipe)) {
            self.pos += 1;
            let rhs = self.parse_bitand()?;
            lhs = Expr::Binary {
                op: BinaryOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr<'a>, String> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek(), Some(Token::Amp)) {
            self.pos += 1;
            let rhs = self.parse_shift()?;
            lhs = Expr::Binary {
                op: BinaryOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr<'a>, String> {
        let mut lhs = self.parse_add_sub()?;
        loop {
            let op = match self.peek() {
                Some(Token::Shl) => BinaryOp::Shl,
                Some(Token::Shr) => BinaryOp::Shr,
                _ => return Ok(lhs),
            };
            self.pos += 1;
            let rhs = self.parse_add_sub()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
    }

    fn parse_add_sub(&mut self) -> Result<Expr<'a>, String> {
        let mut lhs = self.parse_term()?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => BinaryOp::Add,
                Some(Token::Minus) => BinaryOp::Sub,
                _ => return Ok(lhs),
            };
            self.pos += 1;
            let rhs = self.parse_term()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
    }

    fn parse_term(&mut self) -> Result<Expr<'a>, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => BinaryOp::Mul,
                Some(Token::Slash) => BinaryOp::Div,
                Some(Token::SlashSlash) => BinaryOp::FloorDiv,
                Some(Token::Percent) => BinaryOp::Mod,
                _ => return Ok(lhs),
            };
            self.pos += 1;
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
    }

    /// Standard math/Python precedence: `-x**2 == -(x**2)` and `2**-3 == 2**(-3)`.
    /// Every recursive path passes through here, so nesting depth is guarded once.
    fn parse_unary(&mut self) -> Result<Expr<'a>, String> {
        self.depth += 1;
        if self.depth > self.opts.max_depth {
            self.depth -= 1;
            return Err(format!(
                "expression nests deeper than {}",
                self.opts.max_depth
            ));
        }
        let res = match self.peek() {
            Some(Token::Minus) => {
                self.pos += 1;
                let expr = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(expr),
                })
            }
            Some(Token::Plus) => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(Token::Tilde) => {
                self.pos += 1;
                let expr = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(expr),
                })
            }
            _ => self.parse_power(),
        };
        self.depth -= 1;
        res
    }

    fn parse_power(&mut self) -> Result<Expr<'a>, String> {
        let base = self.parse_primary()?;
        let is_pow = match self.peek() {
            Some(Token::Pow) => true,
            Some(Token::Caret) if self.opts.allow_caret_pow => true,
            _ => false,
        };
        if is_pow {
            self.pos += 1;
            let rhs = self.parse_unary()?;
            return Ok(Expr::Binary {
                op: BinaryOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(rhs),
            });
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<Expr<'a>, String> {
        let tok = self
            .peek()
            .ok_or_else(|| "unexpected end of expression".to_string())?;
        match tok {
            Token::Num {
                value,
                is_float,
                int_val,
            } => {
                self.pos += 1;
                Ok(Expr::Num {
                    value,
                    is_float,
                    int_val,
                })
            }
            Token::LParen => {
                self.pos += 1;
                let inner = self.parse_comparison()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err("expected ')'".to_string());
                }
                self.pos += 1;
                Ok(inner)
            }
            Token::Ident(name) => {
                self.pos += 1;
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_comparison()?);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        return Err(format!("expected ')' after {name}(...)"));
                    }
                    self.pos += 1;
                    Ok(Expr::Call { name, args })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::expr_vm::ExprProgram;
    use crate::point_expr::Program as PointProgram;

    fn eval_both(expr: &str, bands_f64: &[f64]) -> (f32, f64) {
        let vm = ExprProgram::compile(expr)
            .unwrap_or_else(|e| panic!("expr_vm failed to compile `{expr}`: {e}"));
        let pt = PointProgram::parse(expr, bands_f64.len())
            .unwrap_or_else(|e| panic!("point_expr failed to parse `{expr}`: {e}"));
        let vm_bands: Vec<f32> = vm
            .used_bands
            .iter()
            .map(|&b| bands_f64[(b - 1) as usize] as f32)
            .collect();
        (vm.eval(&vm_bands), pt.eval(0, bands_f64))
    }

    #[test]
    fn expr_vm_and_point_expr_agree_on_shared_corpus() {
        // 4 bands with clean integer values (so bitwise, shift, floor-div, mod, and
        // arithmetic are exact in both f32 and f64).
        let bands = [77.0_f64, 81.0, 4.0, 21824.0];

        // Exact agreement (integers, comparisons, bitwise, shifts, unary, where, predicates).
        let exact_corpus = [
            // Arithmetic & precedence
            "b1 + b2",
            "b2 - b1",
            "b1 * b3",
            "b1 + b2 * b3",
            "(b1 + b2) * -b3",
            "-b3 ** 2",
            "b3 ** 2 ** 2",
            "2 ** -3",
            "b1 // 7",
            "b1 % 7",
            "b1 % 8",
            "(-b1) % 7",
            "b1 % (-7)",
            // Unary
            "-b1",
            "+b1",
            "-(b2 - b1)",
            "~b1",
            // Comparisons
            "b1 < b2",
            "b1 <= b2",
            "b1 > b2",
            "b1 >= b2",
            "b1 == b1",
            "b1 != b2",
            "b1 == b2",
            // Bitwise & logical `|`, `&`, `~`, shifts
            "(b1 > 50) & (b2 < 100)",
            "(b1 > 100) | (b2 > 50)",
            "~(b1 > 100)",
            "b1 & b2",
            "b1 | b2",
            "b1 << 2",
            "b1 >> 2",
            "1 + 2 << 1",
            "b1 & 3 << 2",
            "b1 << 1 < 1000",
            "~(b1 << 1)",
            "b4 >> 8 & 3 == 1",
            // Functional bitwise & QA helpers
            "bitand(b4, 24) == 0",
            "bitor(8, 4)",
            "xor(10, 12)",
            "bitxor(b1, b2)",
            "bitnot(8)",
            "shl(3, 4)",
            "shr(b4, 8) & 3",
            "bit(b4, 3)",
            "~bit(b4, 3)",
            "in(b3, 1, 2, 3, 4, 9)",
            "~in(b3, 1, 2, 3, 8, 9)",
            // Conditional `where`
            "where(b1 > b2, b1, b2)",
            "where((b1 > 50) & (b2 > 50), b1 + b2, 0)",
            "where(b1 == b2, 1, -1)",
            // Rounding / min-max / predicates (non-halfway values)
            "floor(b1 / 7)",
            "ceil(b1 / 7)",
            "round(b1 / 7)",
            "minimum(b1, b2)",
            "maximum(b1, b2)",
            "isfinite(b1)",
            "isnan(b1)",
            "isinf(b1)",
            // Logical NOT over predicates, boolean `where`, and boolean combinations (#1184)
            "~isfinite(b1)",
            "~isnan(b1)",
            "~isinf(b1)",
            "~~isfinite(b1)",
            "where(~isfinite(b1), 0, b1)",
            "where(~isnan(b1), b1, 0)",
            "~where(b1 > 50, isfinite(b2), isnan(b2))",
            "~where(b1 > 100, isfinite(b2), isnan(b2))",
            "~where(b1 > 50, b1, b2)",
            "~(isnan(b1) | isinf(b1))",
            "~(isfinite(b1) & (b1 > 50))",
            "~bitand(b1 > 50, b2 > 50)",
            "~bitor(b1 > 100, b2 > 50)",
            "~xor(b1 > 50, b2 > 50)",
            "~bitxor(b1 > 100, b2 > 50)",
            "~bitand(b1, b2)",
            "~bitor(b1, b2)",
            "~xor(b1, b2)",
            // Case-insensitive band names & multi-band indexing
            "B1 + B2 + b3 + B4",
        ];

        for expr in exact_corpus {
            let (vm_val, pt_val) = eval_both(expr, &bands);
            assert_eq!(
                vm_val as f64, pt_val,
                "exact parity mismatch for `{expr}`: expr_vm={vm_val}, point_expr={pt_val}"
            );
        }

        // Predicate & logical-NOT parity over non-finite inputs (NaN, +inf, -inf) (#1184).
        let nonfinite_exprs = [
            "isfinite(b1)",
            "isnan(b1)",
            "isinf(b1)",
            "~isfinite(b1)",
            "~isnan(b1)",
            "~isinf(b1)",
            "where(~isfinite(b1), 0, b1)",
            "~(isnan(b1) | isinf(b1))",
        ];
        for sample in [5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for expr in nonfinite_exprs {
                let (vm_val, pt_val) = eval_both(expr, &[sample]);
                assert_eq!(
                    vm_val as f64, pt_val,
                    "non-finite parity mismatch for `{expr}` on {sample}: expr_vm={vm_val}, point_expr={pt_val}"
                );
            }
        }

        // Floating-point & transcendental corpus: agree within f32 precision (~1e-5 relative).
        let float_corpus = [
            "(b2 - b1) / (b2 + b1)",
            "2.5 * (b2 - b1) / (b2 + 6 * b1 - 7.5 * b3 + 1)",
            "sqrt(b1)",
            "abs(-b1 / 3)",
            "exp(b3 / 10)",
            "expm1(b3 / 10)",
            "log(b1)",
            "log10(b1)",
            "log1p(b1)",
            "sin(b3)",
            "cos(b3)",
            "tan(b3)",
            "arcsin(b3 / 10)",
            "arccos(b3 / 10)",
            "arctan(b3)",
            "arctan2(b1, b2)",
            "sinh(b3 / 10)",
            "cosh(b3 / 10)",
            "tanh(b3 / 10)",
        ];

        for expr in float_corpus {
            let (vm_val, pt_val) = eval_both(expr, &bands);
            let diff = ((vm_val as f64) - pt_val).abs();
            let tol = 1e-5 * pt_val.abs().max(1.0);
            assert!(
                diff <= tol,
                "float parity mismatch for `{expr}`: expr_vm={vm_val}, point_expr={pt_val}, diff={diff}, tol={tol}"
            );
        }
    }

    #[test]
    fn expr_vm_and_point_expr_documented_divergences_and_shared_rejections() {
        // Intentional divergence 1: division-by-zero guard.
        // - expr_vm returns NaN (transparent/nodata pixel in tile rendering) when |denom| < 1e-12.
        // - point_expr applies numpy `nan_to_num` when all referenced bands are finite
        //   (1/0 -> f64::MAX, 0/0 -> 0.0).
        let (vm_inf, pt_inf) = eval_both("b1 / b2", &[1.0, 0.0]);
        assert!(vm_inf.is_nan());
        assert_eq!(pt_inf, f64::MAX);

        let (vm_nan, pt_nan) = eval_both("b1 / b2", &[0.0, 0.0]);
        assert!(vm_nan.is_nan());
        assert_eq!(pt_nan, 0.0);

        // Unified `round` on exact half-way values (#932):
        // Both `expr_vm` (`f32::round_ties_even`), `point_expr` (`f64::round_ties_even`),
        // and WGSL `round()` (spec §17.4.37) use round-half-to-even (matching NumPy).
        for (input, expected) in [
            (-2.5, -2.0),
            (-1.5, -2.0),
            (0.5, 0.0),
            (1.5, 2.0),
            (2.5, 2.0),
        ] {
            let (vm_half, pt_half) = eval_both("round(b1)", &[input]);
            assert_eq!(
                vm_half as f64, expected,
                "expr_vm round({input}) expected {expected}, got {vm_half}"
            );
            assert_eq!(
                pt_half, expected,
                "point_expr round({input}) expected {expected}, got {pt_half}"
            );
        }

        // Shared syntax rejections via the unified `expr_ast` parser:
        let rejected = [
            "b1 < b2 < 3",
            "b1 > 100 | b2 > 5",
            "(b1 + b2",
            "b1 +",
            "b1 b2",
            "b1 = b2",
            "b1 ! b2",
            &format!("{}b1{}", "(".repeat(100), ")".repeat(100)),
        ];
        for bad in rejected {
            assert!(
                ExprProgram::compile(bad).is_err(),
                "expr_vm should reject `{bad}`"
            );
            assert!(
                PointProgram::parse(bad, 2).is_err(),
                "point_expr should reject `{bad}`"
            );
        }
    }

    #[test]
    fn expr_dialect_corpus_signed_zero_tiny_mod_case_and_shift_width() {
        // 1. Signed-zero quadrants for `arctan2`: both evaluators follow IEEE-754.
        for (y, x, expected) in [
            (0.0_f64, -0.0_f64, std::f64::consts::PI),
            (-0.0_f64, -0.0_f64, -std::f64::consts::PI),
            (0.0_f64, 0.0_f64, 0.0_f64),
            (-0.0_f64, 0.0_f64, -0.0_f64),
        ] {
            let (vm_val, pt_val) = eval_both("arctan2(b1, b2)", &[y, x]);
            assert!(
                ((vm_val as f64) - expected).abs() < 1e-5,
                "expr_vm arctan2({y}, {x}): got {vm_val}, expected {expected}"
            );
            assert!(
                (pt_val - expected).abs() < 1e-12,
                "point_expr arctan2({y}, {x}): got {pt_val}, expected {expected}"
            );
            assert_eq!(vm_val.is_sign_negative(), expected.is_sign_negative());
            assert_eq!(pt_val.is_sign_negative(), expected.is_sign_negative());
        }

        // 2. Tiny power-of-two `%` divisor (`2^-40 = 9.094947e-13 < 1e-12`):
        // TileF32 (`expr_vm`) must apply the `< 1e-12` divisor guard and return NaN.
        let vm_tiny = ExprProgram::compile("b1 % 9.094947e-13").unwrap();
        assert!(vm_tiny.eval(&[1.5]).is_nan());

        // 3. `1 << 32` dialect expectation:
        // TileF32 shifts in 32-bit width (`>= 32 -> 0.0`), PointF64 shifts in 64-bit (`2^32`).
        let (vm_shl, pt_shl) = eval_both("1 << 32", &[1.0]);
        assert_eq!(vm_shl, 0.0);
        assert_eq!(pt_shl, 4_294_967_296.0);

        // 4. Mixed-case function calls agree across both dialects.
        let bands = [77.0_f64, 81.0];
        let (vm_sqrt, pt_sqrt) = eval_both("sQrT(B1)", &bands);
        assert!(((vm_sqrt as f64) - pt_sqrt).abs() < 1e-5);
        let (vm_min, pt_min) = eval_both("MINIMUM(b1, b2)", &bands);
        assert_eq!(vm_min as f64, pt_min);
        assert_eq!(pt_min, 77.0);
        let (vm_not, pt_not) = eval_both("~ISNAN(B1)", &bands);
        assert_eq!(vm_not as f64, pt_not);
        assert_eq!(pt_not, 1.0);

        // 5. Denominator guard boundary `1e-12 <= |d| < 1e-6` (both signs):
        // Both `expr_vm` and `point_expr` return finite agreeing quotients; `|d| < 1e-12` -> NaN in `expr_vm`.
        for d in [1e-9_f64, -1e-9_f64, 1e-7_f64, -1e-7_f64] {
            let (vm_q, pt_q) = eval_both("b1 / b2", &[1.0, d]);
            assert!(vm_q.is_finite(), "expected finite for d={d}, got {vm_q}");
            let rel = ((vm_q as f64) - pt_q).abs() / pt_q.abs();
            assert!(rel < 1e-5, "d={d}: vm={vm_q} vs pt={pt_q} (rel={rel})");
        }
        for d in [1e-13_f64, -1e-13_f64] {
            let (vm_q, _) = eval_both("b1 / b2", &[1.0, d]);
            assert!(vm_q.is_nan(), "expected NaN for d={d}, got {vm_q}");
        }

        // 6. Mixed boolean/numeric `where` under `~` lowers to integer NOT in both dialects,
        //    and out-of-range `bit(x, 32)` returns NaN in tile (0.0 via nan_to_num in point).
        let (vm_mix, pt_mix) = eval_both("~where(b1 > 50, isfinite(b2), b2)", &[77.0, 81.0]);
        assert_eq!(vm_mix, -2.0);
        assert_eq!(pt_mix, -2.0);

        let (vm_bit32, pt_bit32) = eval_both("bit(b1, 32)", &[77.0]);
        assert!(vm_bit32.is_nan());
        assert_eq!(pt_bit32, 0.0);

        // 7. PointF64 result policy on infinite band input (non-NaN triggers nan_to_num).
        let pt_inf = PointProgram::parse("b1 + 1", 1).unwrap();
        assert_eq!(pt_inf.eval(0, &[f64::INFINITY]), f64::MAX);
    }
}
