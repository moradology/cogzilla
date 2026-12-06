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
            "isfinite" => Some((ResolvedCall::IsFinite, 1)),
            "isnan" => Some((ResolvedCall::IsNan, 1)),
            "isinf" => Some((ResolvedCall::IsInf, 1)),
            // Shared binary
            "minimum" => Some((ResolvedCall::Minimum, 2)),
            "maximum" => Some((ResolvedCall::Maximum, 2)),
            "xor" => Some((ResolvedCall::BitXor, 2)),
            // Shared ternary
            "where" => Some((ResolvedCall::Where, 3)),
            // TileF32-only functions & aliases
            "log2" if self == Self::TileF32 => Some((ResolvedCall::Log2, 1)),
            "db" if self == Self::TileF32 => Some((ResolvedCall::Db, 1)),
            "sign" if self == Self::TileF32 => Some((ResolvedCall::Sign, 1)),
            "trunc" if self == Self::TileF32 => Some((ResolvedCall::Trunc, 1)),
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
            Self::IsFinite | Self::IsNan | Self::IsInf | Self::In(_) => true,
            Self::Where => arg_bools.len() >= 3 && arg_bools[1] && arg_bools[2],
            _ => false,
        }
    }
}

macro_rules! pilot_result_kind_returns_bool {
    (AlwaysDouble, $arg_bools:ident) => {
        false
    };
    (AlwaysBool, $arg_bools:ident) => {
        true
    };
    (JoinWhole, $arg_bools:ident) => {
        false
    };
    (JoinWhole1, $arg_bools:ident) => {
        false
    };
    (JoinOperands, $arg_bools:ident) => {
        $arg_bools.len() >= 2 && $arg_bools[0] && $arg_bools[1]
    };
}

macro_rules! define_pilot_ast_bindings {
    (
        $($variant:ident: $name:literal, [$($alias:literal),*], $arity:ident, $result_kind:ident, $point_plain:literal,
            $point_kind:ident($($point_arg:tt)*), $vm_scalar:path, $vm_row_kind:ident($($vm_row_arg:tt)*), $wire:literal, $wgsl_fn:literal, cases $cases:tt;)*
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
mod tests;
