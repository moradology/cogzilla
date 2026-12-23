//! CQL2 text to CQL2 JSON, written to give the JSON titiler-pgstac's converter (the `cql2`
//! library, 0.6) gives for the same text, so that a collection filtered by a text filter is
//! registered in pgSTAC under the same hash.
//!
//! What matters for that: every number is a float (`20` is `20.0`), chains of `AND` or of
//! `OR` are one flat list, `NOT LIKE`/`NOT IN`/`NOT BETWEEN`/`IS NOT NULL` are a `not`
//! around the plain operator, a leading minus on anything but a number is a product with
//! `-1.0`, timestamps are brought to UTC, and WKT becomes GeoJSON.
//!
//! A filter that parses is then checked against the shape the CQL2 schema asks for, as the
//! library's `validate()` does; what fails either step is an error for the caller to turn
//! into a `422`. Where the library accepts something by accident (a WKT it cannot read
//! becomes a function call named `POINT`), this parser rejects it instead.

use serde_json::{Value, json};

use crate::CatalogError;
use crate::datetime::normalize_rfc3339_timestamp;

/// Largest integer magnitude (`2^53`) that round-trips losslessly through IEEE 754 `f64`.
const MAX_EXACT_F64_INT: u64 = 1u64 << 53;

#[inline]
fn fits_exact_f64_i64(v: i64) -> bool {
    v.unsigned_abs() <= MAX_EXACT_F64_INT
}

#[inline]
fn fits_exact_f64_u64(v: u64) -> bool {
    v <= MAX_EXACT_F64_INT
}

/// The CQL2 JSON for a CQL2 text filter.
///
/// Integers within `±2^53` are written as floats for titiler-pgstac hash compatibility, while
/// integers outside that range are preserved as exact JSON integers to avoid `f64` rounding.
pub fn to_json(text: &str) -> Result<Value, CatalogError> {
    parse_to_json(text, false)
}

/// The CQL2 JSON for a CQL2 text filter, preserving all integer literals as exact JSON integers.
pub fn to_json_exact(text: &str) -> Result<Value, CatalogError> {
    parse_to_json(text, true)
}

fn parse_to_json(text: &str, preserve_ints: bool) -> Result<Value, CatalogError> {
    let mut parser = Parser {
        src: text,
        pos: 0,
        depth: 0,
        preserve_ints,
    };
    let expr = parser.expr()?;
    parser.skip_space();
    if parser.pos != parser.src.len() {
        return Err(parser.unexpected());
    }
    if !expr.is_object() || !is_boolean(&expr) {
        return Err(CatalogError::InvalidCql2(
            "the filter is not a valid CQL2 boolean expression".into(),
        ));
    }
    Ok(expr)
}

/// A filter given as CQL2 JSON where text was expected, as the reference's converter
/// writes it back: operators in lower case, timestamps in UTC, lossless numbers as floats,
/// and nothing kept in an expression but what CQL2 puts there.
pub fn json_to_json(filter: &Value) -> Result<Value, CatalogError> {
    normalize_json(filter, false)
}

/// A filter given as CQL2 JSON, normalized while preserving all integer literals as exact JSON
/// integers.
pub fn json_to_json_exact(filter: &Value) -> Result<Value, CatalogError> {
    normalize_json(filter, true)
}

fn normalize_json(filter: &Value, preserve_ints: bool) -> Result<Value, CatalogError> {
    let expr = tidy(filter, 0, preserve_ints)?;
    if op_of(&expr).is_none() || !is_boolean(&expr) {
        return Err(CatalogError::InvalidCql2(
            "the filter is not a valid CQL2 boolean expression".into(),
        ));
    }
    Ok(expr)
}

/// Every lossless-in-`f64` number in a JSON value as a float: `50` is written `50.0`, while
/// integers with `|n| > 2^53` stay exact JSON integers.
fn numbers_as_floats(value: &mut Value) {
    match value {
        Value::Number(n) if !n.is_f64() => {
            let lossless = n
                .as_i64()
                .map(fits_exact_f64_i64)
                .or_else(|| n.as_u64().map(fits_exact_f64_u64))
                .unwrap_or(false);
            if lossless && let Some(f) = n.as_f64().and_then(serde_json::Number::from_f64) {
                *n = f;
            }
        }
        Value::Array(items) => items.iter_mut().for_each(numbers_as_floats),
        Value::Object(fields) => fields.values_mut().for_each(numbers_as_floats),
        _ => {}
    }
}

fn interval_endpoint(text: &str) -> Result<Value, CatalogError> {
    // A timestamp is known by what it is once brought to UTC.
    let utc = normalize_timestamp(text);
    if text == ".." || is_date(text) {
        Ok(json!(text))
    } else if is_timestamp(&utc) {
        Ok(json!(utc))
    } else {
        Err(CatalogError::InvalidCql2(format!(
            "'{text}' is not a date or a timestamp"
        )))
    }
}

fn tidy(v: &Value, depth: usize, preserve_ints: bool) -> Result<Value, CatalogError> {
    if depth > MAX_DEPTH {
        return Err(CatalogError::InvalidCql2(
            "the filter is nested too deeply".into(),
        ));
    }
    match v {
        Value::Null => Err(CatalogError::InvalidCql2(
            "null is not a CQL2 expression".into(),
        )),
        Value::Bool(_) | Value::String(_) => Ok(v.clone()),
        Value::Number(_) => {
            let mut number = v.clone();
            if !preserve_ints {
                numbers_as_floats(&mut number);
            }
            Ok(number)
        }
        Value::Array(items) => Ok(Value::Array(
            items
                .iter()
                .map(|i| tidy(i, depth + 1, preserve_ints))
                .collect::<Result<_, _>>()?,
        )),
        Value::Object(fields) => {
            if let Some(name) = fields.get("op") {
                let (Some(name), Some(args)) =
                    (name.as_str(), fields.get("args").and_then(Value::as_array))
                else {
                    return Err(CatalogError::InvalidCql2(
                        "an operation needs an `op` and a list of `args`".into(),
                    ));
                };
                let lower = name.to_lowercase();
                let name = canonical_op_name(&lower).unwrap_or(lower.as_str());
                let args = args
                    .iter()
                    .map(|a| tidy(a, depth + 1, preserve_ints))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(op(name, args))
            } else if let Some(name) = fields.get("property") {
                let name = name.as_str().ok_or_else(|| {
                    CatalogError::InvalidCql2("a property is named by a string".into())
                })?;
                Ok(json!({ "property": name }))
            } else if let Some(text) = fields.get("timestamp") {
                let utc = text
                    .as_str()
                    .map(normalize_timestamp)
                    .filter(|t| is_timestamp(t))
                    .ok_or_else(|| CatalogError::InvalidCql2("not a timestamp".into()))?;
                Ok(json!({ "timestamp": utc }))
            } else if let Some(text) = fields.get("date") {
                let text = text
                    .as_str()
                    .filter(|t| is_date(t))
                    .ok_or_else(|| CatalogError::InvalidCql2("not a date".into()))?;
                Ok(json!({ "date": text }))
            } else if let Some(ends) = fields.get("interval") {
                let ends = ends
                    .as_array()
                    .filter(|e| e.len() == 2)
                    .ok_or_else(|| CatalogError::InvalidCql2("an interval has two ends".into()))?;
                let ends = ends
                    .iter()
                    .map(|end| match end {
                        Value::String(text) => interval_endpoint(text),
                        other => tidy(other, depth + 1, preserve_ints),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(json!({ "interval": ends }))
            } else if fields.contains_key("bbox")
                || fields.get("type").is_some_and(Value::is_string)
            {
                // A box or a GeoJSON geometry is kept whole.
                let mut shape = v.clone();
                if !preserve_ints {
                    numbers_as_floats(&mut shape);
                }
                Ok(shape)
            } else {
                Err(CatalogError::InvalidCql2("not a CQL2 expression".into()))
            }
        }
    }
}

/// Nesting allowed before the parser gives up, so a hostile filter cannot exhaust the stack.
const MAX_DEPTH: usize = 64;

const SPATIAL: [&str; 8] = [
    "s_contains",
    "s_crosses",
    "s_disjoint",
    "s_equals",
    "s_intersects",
    "s_overlaps",
    "s_touches",
    "s_within",
];
const TEMPORAL: [&str; 15] = [
    "t_after",
    "t_before",
    "t_contains",
    "t_disjoint",
    "t_during",
    "t_equals",
    "t_finishedBy",
    "t_finishes",
    "t_intersects",
    "t_meets",
    "t_metBy",
    "t_overlappedBy",
    "t_overlaps",
    "t_startedBy",
    "t_starts",
];
const ARRAY: [&str; 4] = ["a_containedBy", "a_contains", "a_equals", "a_overlaps"];
const COMPARISON: [&str; 6] = ["=", "<>", "<", "<=", ">", ">="];
const ARITHMETIC: [&str; 7] = ["+", "-", "*", "/", "%", "^", "div"];
const WKT_TYPES: [(&str, &str); 7] = [
    ("point", "Point"),
    ("linestring", "LineString"),
    ("polygon", "Polygon"),
    ("multipoint", "MultiPoint"),
    ("multilinestring", "MultiLineString"),
    ("multipolygon", "MultiPolygon"),
    ("geometrycollection", "GeometryCollection"),
];

fn canonical_op_name(name: &str) -> Option<&'static str> {
    if name.eq_ignore_ascii_case("isNull") {
        return Some("isNull");
    }
    SPATIAL
        .iter()
        .chain(&TEMPORAL)
        .chain(&ARRAY)
        .chain(&["casei", "accenti"])
        .copied()
        .find(|canonical| canonical.eq_ignore_ascii_case(name))
}

fn op(name: &str, args: Vec<Value>) -> Value {
    json!({ "op": name, "args": args })
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
    preserve_ints: bool,
}

impl Parser<'_> {
    fn rest(&self) -> &str {
        &self.src[self.pos..]
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn skip_space(&mut self) {
        while let Some(c) = self.peek().filter(|c| c.is_whitespace()) {
            self.pos += c.len_utf8();
        }
    }

    fn unexpected(&self) -> CatalogError {
        CatalogError::InvalidCql2(match self.peek() {
            Some(c) => format!("unexpected '{c}' at position {}", self.pos + 1),
            None => "unexpected end of the filter".into(),
        })
    }

    /// Take `token` (after white space) if it is next.
    fn eat(&mut self, token: &str) -> bool {
        self.skip_space();
        if self.rest().starts_with(token) {
            self.pos += token.len();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, token: &str) -> Result<(), CatalogError> {
        if self.eat(token) {
            Ok(())
        } else {
            Err(self.unexpected())
        }
    }

    /// Take a keyword in operator position, whatever its case. As in the library's grammar
    /// it does not have to be followed by a space: `a=1AND b=2` is two comparisons.
    fn eat_keyword(&mut self, keyword: &str) -> bool {
        self.skip_space();
        let rest = self.rest();
        if rest.len() >= keyword.len()
            && rest.is_char_boundary(keyword.len())
            && rest[..keyword.len()].eq_ignore_ascii_case(keyword)
        {
            self.pos += keyword.len();
            true
        } else {
            false
        }
    }

    /// An identifier: a letter, then letters, digits, `_`, `:` and `.`.
    fn identifier(&mut self) -> Option<&str> {
        let rest = &self.src[self.pos..];
        let mut end = 0;
        for (i, c) in rest.char_indices() {
            let ok = if i == 0 {
                c.is_alphabetic()
            } else {
                c.is_alphanumeric() || matches!(c, '_' | ':' | '.')
            };
            if !ok {
                break;
            }
            end = i + c.len_utf8();
        }
        if end == 0 {
            return None;
        }
        self.pos += end;
        Some(&rest[..end])
    }

    fn nested<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, CatalogError>,
    ) -> Result<T, CatalogError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(CatalogError::InvalidCql2(
                "the filter is nested too deeply".into(),
            ));
        }
        let out = f(self);
        self.depth -= 1;
        out
    }

    /// Left-associative operator chains build a left-deep tree; bound them like nesting.
    fn chain_step(&self, chain: &mut usize) -> Result<(), CatalogError> {
        *chain += 1;
        if self.depth + *chain > MAX_DEPTH {
            return Err(CatalogError::InvalidCql2(
                "the filter is nested too deeply".into(),
            ));
        }
        Ok(())
    }

    fn expr(&mut self) -> Result<Value, CatalogError> {
        self.nested(|p| p.chain("OR", "or", Self::and))
    }

    fn and(&mut self) -> Result<Value, CatalogError> {
        self.chain("AND", "and", Self::not)
    }

    /// `a AND b AND c`: one operator over all of them, also when some were in parentheses.
    fn chain(
        &mut self,
        keyword: &str,
        name: &str,
        operand: fn(&mut Self) -> Result<Value, CatalogError>,
    ) -> Result<Value, CatalogError> {
        let first = operand(self)?;
        if !self.eat_keyword(keyword) {
            return Ok(first);
        }
        let mut args = Vec::new();
        let mut push = |v: Value| match v {
            Value::Object(mut o) if o.get("op").and_then(Value::as_str) == Some(name) => {
                match o.remove("args") {
                    Some(Value::Array(inner)) => args.extend(inner),
                    other => args.extend(other),
                }
            }
            v => args.push(v),
        };
        push(first);
        loop {
            push(operand(self)?);
            if !self.eat_keyword(keyword) {
                break;
            }
        }
        Ok(op(name, args))
    }

    fn not(&mut self) -> Result<Value, CatalogError> {
        self.skip_space();
        let start = self.pos;
        if self
            .identifier()
            .is_some_and(|w| w.eq_ignore_ascii_case("not"))
        {
            let inner = self.nested(Self::not)?;
            return Ok(op("not", vec![inner]));
        }
        self.pos = start;
        self.predicate()
    }

    fn predicate(&mut self) -> Result<Value, CatalogError> {
        let left = self.arith()?;
        self.skip_space();
        for (token, name) in [
            ("<>", "<>"),
            ("!=", "<>"),
            ("<=", "<="),
            (">=", ">="),
            ("=", "="),
            ("<", "<"),
            (">", ">"),
        ] {
            if self.eat(token) {
                let right = self.arith()?;
                return Ok(op(name, vec![left, right]));
            }
        }
        if self.eat_keyword("IS") {
            let negated = self.eat_keyword("NOT");
            if !self.eat_keyword("NULL") {
                return Err(self.unexpected());
            }
            let test = op("isNull", vec![left]);
            return Ok(if negated { op("not", vec![test]) } else { test });
        }
        let before_not = self.pos;
        let negated = self.eat_keyword("NOT");
        let test = if self.eat_keyword("LIKE") {
            let pattern = self.arith()?;
            op("like", vec![left, pattern])
        } else if self.eat_keyword("BETWEEN") {
            let low = self.arith()?;
            if !self.eat_keyword("AND") {
                return Err(self.unexpected());
            }
            let high = self.arith()?;
            op("between", vec![left, low, high])
        } else if self.eat_keyword("IN") {
            self.expect("(")?;
            let items = self.list()?;
            op("in", vec![left, Value::Array(items)])
        } else if negated {
            self.pos = before_not;
            return Err(self.unexpected());
        } else {
            return Ok(left);
        };
        Ok(if negated { op("not", vec![test]) } else { test })
    }

    /// One or more expressions up to the closing parenthesis, the opening one being taken.
    fn list(&mut self) -> Result<Vec<Value>, CatalogError> {
        let mut items = vec![self.expr()?];
        while self.eat(",") {
            items.push(self.expr()?);
        }
        self.expect(")")?;
        Ok(items)
    }

    fn arith(&mut self) -> Result<Value, CatalogError> {
        let mut left = self.term()?;
        let mut chain = 0usize;
        loop {
            let name = if self.eat("+") {
                "+"
            } else if self.eat("-") {
                "-"
            } else {
                return Ok(left);
            };
            self.chain_step(&mut chain)?;
            left = op(name, vec![left, self.term()?]);
        }
    }

    fn term(&mut self) -> Result<Value, CatalogError> {
        let mut left = self.power()?;
        let mut chain = 0usize;
        loop {
            let name = if self.eat("*") {
                "*"
            } else if self.eat("/") {
                "/"
            } else if self.eat("%") {
                "%"
            } else if self.eat_keyword("div") {
                "div"
            } else {
                return Ok(left);
            };
            self.chain_step(&mut chain)?;
            left = op(name, vec![left, self.power()?]);
        }
    }

    fn power(&mut self) -> Result<Value, CatalogError> {
        let mut left = self.unary()?;
        let mut chain = 0usize;
        while self.eat("^") {
            self.chain_step(&mut chain)?;
            left = op("^", vec![left, self.unary()?]);
        }
        Ok(left)
    }

    fn int_value(&self, v: i64) -> Value {
        if !self.preserve_ints && fits_exact_f64_i64(v) {
            json!(v as f64)
        } else {
            json!(v)
        }
    }

    fn uint_value(&self, v: u64) -> Value {
        if !self.preserve_ints && fits_exact_f64_u64(v) {
            json!(v as f64)
        } else {
            json!(v)
        }
    }

    fn negate_number(&self, n: &serde_json::Number) -> Result<Value, CatalogError> {
        if let Some(i) = n.as_i64() {
            return Ok(match i.checked_neg() {
                Some(neg) => self.int_value(neg),
                None => self.uint_value(i.unsigned_abs()),
            });
        }
        if let Some(u) = n.as_u64() {
            if u == i64::MIN.unsigned_abs() {
                return Ok(self.int_value(i64::MIN));
            }
            return Err(CatalogError::InvalidCql2(format!(
                "integer '-{u}' is out of range"
            )));
        }
        Ok(json!(-n.as_f64().unwrap_or(0.0)))
    }

    fn unary(&mut self) -> Result<Value, CatalogError> {
        if self.eat("-") {
            let inner = self.nested(|parser| {
                parser.skip_space();
                if parser.peek().is_some_and(|c| c.is_ascii_digit()) {
                    parser.number(true)
                } else {
                    parser.unary()
                }
            })?;
            return match &inner {
                Value::Number(n) => self.negate_number(n),
                _ => Ok(op("*", vec![self.int_value(-1), inner])),
            };
        }
        if self.eat("+") {
            // A plus sign is only taken in front of a number.
            return if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.number(false)
            } else {
                Err(self.unexpected())
            };
        }
        self.primary()
    }

    fn number(&mut self, negated: bool) -> Result<Value, CatalogError> {
        let bytes = self.rest().as_bytes();
        let digits = |from: usize| {
            bytes[from..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count()
        };
        let mut end = digits(0);
        if end == 0 {
            return Err(self.unexpected());
        }
        let mut is_float_syntax = false;
        if bytes.get(end) == Some(&b'.') {
            is_float_syntax = true;
            end += 1 + digits(end + 1);
        }
        if matches!(bytes.get(end), Some(b'e' | b'E')) {
            let sign = usize::from(matches!(bytes.get(end + 1), Some(b'+' | b'-')));
            let exponent = digits(end + 1 + sign);
            if exponent > 0 {
                is_float_syntax = true;
                end += 1 + sign + exponent;
            }
        }
        let text = &self.rest()[..end];
        if !is_float_syntax {
            if let Ok(v) = text.parse::<i64>() {
                self.pos += end;
                return Ok(self.int_value(v));
            }
            if let Ok(v) = text.parse::<u64>() {
                self.pos += end;
                return Ok(self.uint_value(v));
            }
            // Preserve the reference converter's float fallback for large positive
            // integers, but never round an overflowing negative integer literal.
            if negated {
                return Err(CatalogError::InvalidCql2(format!(
                    "integer '-{text}' is out of range"
                )));
            }
        }
        let value: f64 = text
            .parse()
            .map_err(|_| CatalogError::InvalidCql2(format!("'{text}' is not a number")))?;
        if !value.is_finite() {
            return Err(CatalogError::InvalidCql2(format!(
                "'{text}' is not a finite number"
            )));
        }
        self.pos += end;
        Ok(json!(value))
    }

    /// A quoted run with the quote doubled to stand for itself, the opening quote being next.
    fn quoted(&mut self, quote: char) -> Result<String, CatalogError> {
        let mut out = String::new();
        let mut chars = self.rest().char_indices().skip(1).peekable();
        while let Some((i, c)) = chars.next() {
            if c != quote {
                out.push(c);
            } else if chars.peek().is_some_and(|(_, next)| *next == quote) {
                out.push(quote);
                chars.next();
            } else {
                self.pos += i + 1;
                return Ok(out);
            }
        }
        Err(CatalogError::InvalidCql2(
            "a quoted value is not closed".into(),
        ))
    }

    fn primary(&mut self) -> Result<Value, CatalogError> {
        self.skip_space();
        let Some(c) = self.peek() else {
            return Err(self.unexpected());
        };
        if c.is_ascii_digit() {
            return self.number(false);
        }
        if c == '\'' {
            return self.quoted('\'').map(Value::String);
        }
        if c == '"' {
            return self.quoted('"').map(|name| json!({ "property": name }));
        }
        if c == '(' {
            self.pos += 1;
            let mut items = self.list()?;
            // One expression in parentheses is that expression; several are an array.
            return Ok(if items.len() == 1 {
                items.remove(0)
            } else {
                Value::Array(items)
            });
        }
        let Some(word) = self.identifier().map(str::to_string) else {
            return Err(self.unexpected());
        };
        let lower = word.to_ascii_lowercase();
        match lower.as_str() {
            "true" => return Ok(json!(true)),
            "false" => return Ok(json!(false)),
            "null" => return Ok(Value::Null),
            _ => {}
        }
        // A WKT type, alone (`POINT (..)`, `POINT Z (..)`, `POLYGON EMPTY`) or with its
        // measure attached (`POINTZ(..)`).
        let wkt = WKT_TYPES.iter().find_map(|(name, geojson_type)| {
            let measure = match lower.strip_prefix(name)? {
                "" => None,
                "z" => Some(Measure::Z),
                "m" => Some(Measure::M),
                "zm" => Some(Measure::Zm),
                _ => return None,
            };
            Some((*geojson_type, measure))
        });
        if let Some((geojson_type, attached)) = wkt {
            let mark = self.pos;
            self.skip_space();
            let tagged = self
                .rest()
                .chars()
                .next()
                .is_some_and(|c| matches!(c, 'Z' | 'z' | 'M' | 'm' | 'E' | 'e'));
            if (tagged && attached.is_none()) || self.rest().starts_with('(') {
                return self.wkt(geojson_type, attached);
            }
            self.pos = mark;
        }
        if !self.eat("(") {
            return Ok(json!({ "property": word }));
        }
        let args = if self.eat(")") {
            Vec::new()
        } else {
            self.call_args(&lower)?
        };
        match lower.as_str() {
            "timestamp" | "date" => {
                let [Value::String(text)] = args.as_slice() else {
                    return Err(CatalogError::InvalidCql2(format!(
                        "{} takes one quoted value",
                        word.to_ascii_uppercase()
                    )));
                };
                // Validate literals here even when the enclosing operator accepts any argument.
                tidy(&json!({ lower: text }), self.depth, self.preserve_ints)
            }
            "interval" => {
                let ends = args
                    .into_iter()
                    .map(|v| match v {
                        Value::String(s) => interval_endpoint(&s),
                        other => Ok(other),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(json!({ "interval": ends }))
            }
            "bbox" => Ok(json!({ "bbox": args })),
            _ => Ok(op(canonical_op_name(&word).unwrap_or(&word), args)),
        }
    }

    /// The arguments of a function call, up to its closing parenthesis. In the array
    /// functions a value in parentheses is an array even when it is alone, and so is a
    /// bare literal.
    fn call_args(&mut self, lower_name: &str) -> Result<Vec<Value>, CatalogError> {
        let array_function = ARRAY
            .iter()
            .any(|name| name.eq_ignore_ascii_case(lower_name));
        let mut args = Vec::new();
        loop {
            self.skip_space();
            let arg = if array_function && self.rest().starts_with('(') {
                self.pos += 1;
                Value::Array(self.list()?)
            } else {
                let value = self.expr()?;
                match value {
                    Value::Number(_) | Value::String(_) | Value::Bool(_) if array_function => {
                        json!([value])
                    }
                    other => other,
                }
            };
            args.push(arg);
            if !self.eat(",") {
                break;
            }
        }
        self.expect(")")?;
        Ok(args)
    }

    /// A WKT geometry, its type name being taken already, and its measure too when that
    /// was written onto the name.
    fn wkt(
        &mut self,
        geojson_type: &str,
        attached: Option<Measure>,
    ) -> Result<Value, CatalogError> {
        self.skip_space();
        let tag = self.identifier().map(str::to_ascii_lowercase);
        let measure = match (attached, tag.as_deref()) {
            (Some(measure), None) => measure,
            (None, None) => Measure::Plain,
            (None, Some("z")) => Measure::Z,
            (None, Some("m")) => Measure::M,
            (None, Some("zm")) => Measure::Zm,
            // An empty geometry has no coordinates; a point cannot be written that way.
            (None, Some("empty")) if geojson_type == "GeometryCollection" => {
                return Ok(json!({ "type": geojson_type, "geometries": [] }));
            }
            (None, Some("empty")) if geojson_type != "Point" => {
                return Ok(json!({ "type": geojson_type, "coordinates": [] }));
            }
            _ => {
                return Err(CatalogError::InvalidCql2(
                    "this WKT geometry cannot be read".into(),
                ));
            }
        };
        self.expect("(")?;
        let body = if geojson_type == "GeometryCollection" {
            let mut geometries = Vec::new();
            loop {
                self.skip_space();
                let word = self
                    .identifier()
                    .map(str::to_ascii_lowercase)
                    .unwrap_or_default();
                let inner = WKT_TYPES
                    .iter()
                    .find(|(name, t)| *name == word && *t != "GeometryCollection")
                    .ok_or_else(|| {
                        CatalogError::InvalidCql2(
                            "a GEOMETRYCOLLECTION takes simple geometries".to_string(),
                        )
                    })?;
                geometries.push(self.wkt(inner.1, None)?);
                if !self.eat(",") {
                    break;
                }
            }
            json!({ "type": geojson_type, "geometries": geometries })
        } else {
            let coordinates = match geojson_type {
                "Point" => self.position(measure)?,
                "LineString" => self.positions(measure)?,
                "MultiPoint" => {
                    // Both `(0 0, 1 1)` and `((0 0), (1 1))`.
                    let mut points = Vec::new();
                    loop {
                        let wrapped = self.eat("(");
                        points.push(self.position(measure)?);
                        if wrapped {
                            self.expect(")")?;
                        }
                        if !self.eat(",") {
                            break;
                        }
                    }
                    Value::Array(points)
                }
                "Polygon" | "MultiLineString" => self.sequence(|p| p.ring(measure))?,
                _ => self.sequence(|p| {
                    p.expect("(")?;
                    let rings = p.sequence(|p| p.ring(measure))?;
                    p.expect(")")?;
                    Ok(rings)
                })?,
            };
            // Every position of a geometry has the same number of coordinates.
            fn sizes(v: &Value, out: &mut Vec<usize>) {
                match v.as_array() {
                    Some(items) if items.first().is_some_and(Value::is_number) => {
                        out.push(items.len())
                    }
                    Some(items) => items.iter().for_each(|i| sizes(i, out)),
                    None => {}
                }
            }
            let mut seen = Vec::new();
            sizes(&coordinates, &mut seen);
            if seen.windows(2).any(|w| w[0] != w[1]) {
                return Err(CatalogError::InvalidCql2(
                    "the positions of a WKT geometry differ in dimension".into(),
                ));
            }
            json!({ "type": geojson_type, "coordinates": coordinates })
        };
        self.expect(")")?;
        Ok(body)
    }

    fn sequence(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<Value, CatalogError>,
    ) -> Result<Value, CatalogError> {
        let mut items = vec![item(self)?];
        while self.eat(",") {
            items.push(item(self)?);
        }
        Ok(Value::Array(items))
    }

    fn ring(&mut self, measure: Measure) -> Result<Value, CatalogError> {
        self.expect("(")?;
        let points = self.positions(measure)?;
        self.expect(")")?;
        Ok(points)
    }

    fn positions(&mut self, measure: Measure) -> Result<Value, CatalogError> {
        self.sequence(|p| p.position(measure))
    }

    /// One position: two to four plain decimal numbers separated by spaces.
    fn position(&mut self, measure: Measure) -> Result<Value, CatalogError> {
        let mut numbers: Vec<f64> = Vec::with_capacity(4);
        loop {
            self.skip_space();
            let bytes = self.rest().as_bytes();
            let sign = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
            let digits = |from: usize| {
                bytes[from..]
                    .iter()
                    .take_while(|b| b.is_ascii_digit())
                    .count()
            };
            let whole = digits(sign);
            if whole == 0 {
                break;
            }
            let mut end = sign + whole;
            if bytes.get(end) == Some(&b'.') {
                end += 1 + digits(end + 1);
            }
            if matches!(bytes.get(end), Some(b'e' | b'E')) {
                return Err(CatalogError::InvalidCql2(
                    "WKT coordinates with an exponent are not supported".into(),
                ));
            }
            let text = self.rest()[..end]
                .trim_start_matches('+')
                .trim_end_matches('.');
            let value: f64 = text
                .parse()
                .map_err(|_| CatalogError::InvalidCql2(format!("'{text}' is not a number")))?;
            if !value.is_finite() {
                return Err(CatalogError::InvalidCql2(format!(
                    "WKT coordinate '{text}' is not finite"
                )));
            }
            numbers.push(value);
            self.pos += end;
        }
        let keep = match (measure, numbers.len()) {
            (Measure::Plain, n @ (2 | 3)) => n,
            (Measure::Z, 3) => 3,
            (Measure::M, 3) => 2,
            (Measure::Zm, 4) => 3,
            _ => {
                return Err(CatalogError::InvalidCql2(
                    "a WKT position has the wrong number of coordinates".into(),
                ));
            }
        };
        Ok(json!(&numbers[..keep]))
    }
}

#[derive(Clone, Copy)]
enum Measure {
    Plain,
    Z,
    M,
    Zm,
}

/// A timestamp the way the library writes it: in UTC with a `Z`, seconds always there, and
/// no trailing zeros in the fraction. A value that is not a real date and time is left as
/// it is, for the check that follows to judge.
fn normalize_timestamp(text: &str) -> String {
    // OGC CQL2-Text TIMESTAMP() accepts only uppercase `T` or space as the separator.
    if !matches!(text.as_bytes().get(10), Some(b'T' | b' ')) {
        return text.to_string();
    }
    // The library keeps an already-canonical UTC leap second as written; normalizing would roll
    // it into the next minute. Non-canonical forms (space separator, timezone offset, implicit
    // UTC) still go through `normalize_rfc3339_timestamp` so `is_timestamp` accepts them.
    if text.as_bytes().get(16..19) == Some(b":60") && is_timestamp(text) {
        return text.to_string();
    }
    normalize_rfc3339_timestamp(text).unwrap_or_else(|| text.to_string())
}

fn all_digits(text: &str, lengths: &[usize], separators: &[u8]) -> bool {
    let b = text.as_bytes();
    let mut at = 0;
    for (i, len) in lengths.iter().enumerate() {
        if b.len() < at + len || !b[at..at + len].iter().all(u8::is_ascii_digit) {
            return false;
        }
        at += len;
        if let Some(sep) = separators.get(i) {
            if b.get(at) != Some(sep) {
                return false;
            }
            at += 1;
        }
    }
    at == b.len()
}

fn is_date(text: &str) -> bool {
    if !all_digits(text, &[4, 2, 2], b"--") {
        return false;
    }
    let (Ok(year), Ok(month), Ok(day)) = (
        text[0..4].parse::<i64>(),
        text[5..7].parse::<u32>(),
        text[8..10].parse::<u32>(),
    ) else {
        return false;
    };
    crate::datetime::checked_civil_date(year, month, day).is_some()
}

/// `YYYY-MM-DDTHH:MM:SS[.fff]Z`, the only form the CQL2 schema takes.
fn is_timestamp(text: &str) -> bool {
    let Some(body) = text.strip_suffix('Z') else {
        return false;
    };
    let (seconds, fraction) = body
        .split_once('.')
        .map_or((body, None), |(s, f)| (s, Some(f)));
    all_digits(seconds, &[4, 2, 2, 2, 2, 2], b"--T::")
        && crate::datetime::parse_rfc3339_to_utc_ns(text).is_some()
        && fraction.is_none_or(|f| !f.is_empty() && f.bytes().all(|d| d.is_ascii_digit()))
}

fn op_of(v: &Value) -> Option<(&str, &[Value])> {
    Some((v.get("op")?.as_str()?, v.get("args")?.as_array()?))
}

fn is_property(v: &Value) -> bool {
    v.get("property").is_some_and(Value::is_string)
}

/// A function call that is not one of the language's own operators.
fn is_function(v: &Value) -> bool {
    op_of(v).is_some_and(|(name, args)| {
        let reserved = [
            "and", "or", "not", "like", "between", "in", "isNull", "casei", "accenti",
        ];
        !reserved.contains(&name)
            && !COMPARISON.contains(&name)
            && !ARITHMETIC.contains(&name)
            && !SPATIAL.contains(&name)
            && !TEMPORAL.contains(&name)
            && !ARRAY.contains(&name)
            && args.iter().all(|a| !a.is_null())
    })
}

fn is_numeric(v: &Value) -> bool {
    v.is_number()
        || is_property(v)
        || is_function(v)
        || op_of(v).is_some_and(|(name, args)| {
            ARITHMETIC.contains(&name) && args.len() == 2 && args.iter().all(is_numeric)
        })
}

/// A string-valued expression: a string, a property, a function, or one of those in
/// `casei` or `accenti`.
fn is_character(v: &Value) -> bool {
    v.is_string()
        || is_property(v)
        || is_function(v)
        || op_of(v).is_some_and(|(name, args)| {
            matches!(name, "casei" | "accenti") && args.len() == 1 && is_character(&args[0])
        })
}

fn is_pattern(v: &Value) -> bool {
    v.is_string()
        || op_of(v).is_some_and(|(name, args)| {
            matches!(name, "casei" | "accenti") && args.len() == 1 && is_pattern(&args[0])
        })
}

fn is_instant(v: &Value) -> bool {
    v.get("timestamp")
        .and_then(Value::as_str)
        .is_some_and(is_timestamp)
        || v.get("date").and_then(Value::as_str).is_some_and(is_date)
}

fn is_interval(v: &Value) -> bool {
    v.get("interval")
        .and_then(Value::as_array)
        .is_some_and(|ends| {
            ends.len() == 2
                && ends.iter().all(|e| match e {
                    Value::String(s) => s == ".." || is_date(s) || is_timestamp(s),
                    other => is_property(other) || is_function(other),
                })
        })
}

fn is_scalar(v: &Value) -> bool {
    v.is_boolean() || is_numeric(v) || is_character(v) || is_instant(v)
}

fn is_geometry(v: &Value) -> bool {
    fn min_points(coordinates: &Value, depth: usize, min: usize) -> bool {
        let Some(items) = coordinates.as_array() else {
            return false;
        };
        if depth == 0 {
            items.len() >= min
        } else {
            items.iter().all(|i| min_points(i, depth - 1, min))
        }
    }
    // The schema asks a collection for at least two geometries, none of them a collection.
    if v.get("type").and_then(Value::as_str) == Some("GeometryCollection") {
        return v
            .get("geometries")
            .and_then(Value::as_array)
            .is_some_and(|members| {
                members.len() >= 2
                    && members.iter().all(|m| {
                        m.get("coordinates").is_some()
                            && m.get("type").and_then(Value::as_str).is_some_and(|kind| {
                                kind != "GeometryCollection"
                                    && WKT_TYPES.iter().any(|(_, name)| *name == kind)
                            })
                            && is_geometry(m)
                    })
            });
    }
    if let Some(numbers) = v.get("bbox").and_then(Value::as_array) {
        return matches!(numbers.len(), 4 | 6) && numbers.iter().all(Value::is_number);
    }
    let Some(kind) = v.get("type").and_then(Value::as_str) else {
        return false;
    };
    let Some(coordinates) = v.get("coordinates") else {
        return false;
    };
    match kind {
        "LineString" => min_points(coordinates, 0, 2),
        "MultiLineString" => min_points(coordinates, 1, 2),
        "Polygon" => min_points(coordinates, 1, 4),
        "MultiPolygon" => min_points(coordinates, 2, 4),
        _ => true,
    }
}

/// Whether a value is something the CQL2 schema takes where a truth value is expected.
fn is_boolean(v: &Value) -> bool {
    if v.is_boolean() || is_function(v) {
        return true;
    }
    let Some((name, args)) = op_of(v) else {
        return false;
    };
    match name {
        "and" | "or" => args.len() >= 2 && args.iter().all(is_boolean),
        "not" => args.len() == 1 && is_boolean(&args[0]),
        "like" => args.len() == 2 && is_character(&args[0]) && is_pattern(&args[1]),
        "between" => args.len() == 3 && args.iter().all(is_numeric),
        "in" => {
            args.len() == 2
                && is_scalar(&args[0])
                && args[1]
                    .as_array()
                    .is_some_and(|items| !items.is_empty() && items.iter().all(is_scalar))
        }
        "isNull" => args.len() == 1,
        _ if COMPARISON.contains(&name) => args.len() == 2 && args.iter().all(is_scalar),
        _ if SPATIAL.contains(&name) => {
            args.len() == 2
                && args
                    .iter()
                    .all(|a| is_property(a) || is_function(a) || is_geometry(a))
        }
        _ if TEMPORAL.contains(&name) => {
            args.len() == 2
                && args
                    .iter()
                    .all(|a| is_property(a) || is_function(a) || is_instant(a) || is_interval(a))
        }
        _ if ARRAY.contains(&name) => {
            args.len() == 2
                && args
                    .iter()
                    .all(|a| a.is_array() || is_property(a) || is_function(a))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;
