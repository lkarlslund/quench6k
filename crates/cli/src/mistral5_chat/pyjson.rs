//! JSON as Python's `json` module reads and writes it, which is what mistral_common renders into
//! prompts: objects keep their key order, integers keep every digit, floats print as Python's
//! `repr`, and `dumps(..., ensure_ascii=False)` uses ", " and ": " separators and escapes only
//! control characters, quotes and backslashes.

use anyhow::{Result, anyhow, bail};

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// An integer in canonical decimal form (no leading zeros, no "-0").
    Int(String),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    /// Keys in first-seen order; a repeated key keeps its first position and its last value.
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The value of `key` unless it is missing or null.
    pub fn field(&self, key: &str) -> Option<&Json> {
        self.get(key).filter(|v| !v.is_null())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn str(s: &str) -> Json {
        Json::Str(s.to_string())
    }

    pub fn object(pairs: Vec<(&str, Json)>) -> Json {
        Json::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }

    /// `json.dumps(self, ensure_ascii=False)`.
    pub fn dumps(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(s) => out.push_str(s),
            Json::Float(f) => out.push_str(&float_repr(*f)),
            Json::Str(s) => write_str(s, out),
            Json::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Json::Object(o) => {
                out.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_str(k, out);
                    out.push_str(": ");
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

/// A JSON string literal with Python's escapes for `ensure_ascii=False`.
pub fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)` (and `json.dumps` of a float): the shortest round-trip digits, fixed
/// notation for exponents -4..=15 with at least one decimal, else `d.ddde+XX`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x == 0.0 {
        return format!("{sign}0.0");
    }
    // Rust's `{:e}` prints the shortest round-trip digits: "1.2345e-7", "1e16".
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let point = exp + 1; // digits are 0.d1d2... * 10^point
    let n = digits.len() as i32;
    let body = if -4 < point && point <= 16 {
        if point <= 0 {
            format!("0.{}{digits}", "0".repeat((-point) as usize))
        } else if point >= n {
            format!("{digits}{}.0", "0".repeat((point - n) as usize))
        } else {
            format!("{}.{}", &digits[..point as usize], &digits[point as usize..])
        }
    } else {
        let rest = if n > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        let e = point - 1;
        format!("{}{rest}e{}{:02}", &digits[..1], if e < 0 { '-' } else { '+' }, e.abs())
    };
    format!("{sign}{body}")
}

/// `json.loads(text)`: the whole text (whitespace around allowed) is one value; NaN, Infinity and
/// -Infinity are accepted; control characters inside strings are not.
pub fn parse(text: &str) -> Result<Json> {
    let mut p = Parser { s: text.as_bytes(), i: 0, depth: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != p.s.len() {
        bail!("extra data at byte {}", p.i);
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

/// Python raises RecursionError on deep nesting (mistral_common then keeps the text as a string).
const MAX_DEPTH: usize = 900;
/// Python refuses integers longer than this many digits (`sys.set_int_max_str_digits`).
const MAX_INT_DIGITS: usize = 4300;

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        if self.s[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self) -> Result<Json> {
        let Some(&c) = self.s.get(self.i) else {
            bail!("expecting value at byte {}", self.i);
        };
        match c {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => Ok(Json::Str(self.string()?)),
            b'n' if self.eat("null") => Ok(Json::Null),
            b't' if self.eat("true") => Ok(Json::Bool(true)),
            b'f' if self.eat("false") => Ok(Json::Bool(false)),
            b'N' if self.eat("NaN") => Ok(Json::Float(f64::NAN)),
            b'I' if self.eat("Infinity") => Ok(Json::Float(f64::INFINITY)),
            b'-' if self.eat("-Infinity") => Ok(Json::Float(f64::NEG_INFINITY)),
            b'-' | b'0'..=b'9' => self.number(),
            _ => bail!("expecting value at byte {}", self.i),
        }
    }

    fn nest(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            bail!("nesting too deep");
        }
        Ok(())
    }

    fn object(&mut self) -> Result<Json> {
        self.nest()?;
        self.i += 1;
        let mut out: Vec<(String, Json)> = Vec::new();
        self.ws();
        if self.eat("}") {
            self.depth -= 1;
            return Ok(Json::Object(out));
        }
        loop {
            self.ws();
            if self.s.get(self.i) != Some(&b'"') {
                bail!("expecting property name at byte {}", self.i);
            }
            let k = self.string()?;
            self.ws();
            if !self.eat(":") {
                bail!("expecting ':' at byte {}", self.i);
            }
            self.ws();
            let v = self.value()?;
            match out.iter_mut().find(|(key, _)| *key == k) {
                Some(slot) => slot.1 = v,
                None => out.push((k, v)),
            }
            self.ws();
            if self.eat(",") {
                continue;
            }
            if self.eat("}") {
                self.depth -= 1;
                return Ok(Json::Object(out));
            }
            bail!("expecting ',' or '}}' at byte {}", self.i);
        }
    }

    fn array(&mut self) -> Result<Json> {
        self.nest()?;
        self.i += 1;
        let mut out = Vec::new();
        self.ws();
        if self.eat("]") {
            self.depth -= 1;
            return Ok(Json::Array(out));
        }
        loop {
            self.ws();
            out.push(self.value()?);
            self.ws();
            if self.eat(",") {
                continue;
            }
            if self.eat("]") {
                self.depth -= 1;
                return Ok(Json::Array(out));
            }
            bail!("expecting ',' or ']' at byte {}", self.i);
        }
    }

    fn hex4(&mut self) -> Result<u32> {
        let h = self.s.get(self.i..self.i + 4).ok_or_else(|| anyhow!("short \\u escape"))?;
        let h = std::str::from_utf8(h)?;
        if !h.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("bad \\u escape");
        }
        self.i += 4;
        Ok(u32::from_str_radix(h, 16)?)
    }

    fn string(&mut self) -> Result<String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let start = self.i;
            while self.i < self.s.len() && !matches!(self.s[self.i], b'"' | b'\\') && self.s[self.i] >= 0x20 {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[start..self.i])?);
            let Some(&c) = self.s.get(self.i) else {
                bail!("unterminated string");
            };
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or_else(|| anyhow!("unterminated string"))?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut u = self.hex4()?;
                            if (0xD800..0xDC00).contains(&u) && self.s[self.i..].starts_with(b"\\u") {
                                let save = self.i;
                                self.i += 2;
                                let lo = self.hex4()?;
                                if (0xDC00..0xE000).contains(&lo) {
                                    u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                                } else {
                                    self.i = save;
                                }
                            }
                            // A lone surrogate is a str in Python but not text here.
                            out.push(char::from_u32(u).ok_or_else(|| anyhow!("lone surrogate \\u{u:04x}"))?);
                        }
                        _ => bail!("invalid escape at byte {}", self.i - 1),
                    }
                }
                _ => bail!("invalid control character at byte {}", self.i - 1),
            }
        }
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.i;
        let neg = self.eat("-");
        let int_start = self.i;
        match self.s.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
            _ => bail!("expecting value at byte {start}"),
        }
        let int_end = self.i;
        let mut float = false;
        if self.s.get(self.i) == Some(&b'.') && self.s.get(self.i + 1).is_some_and(u8::is_ascii_digit) {
            float = true;
            self.i += 1;
            while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                self.i += 1;
            }
        }
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            let mut j = self.i + 1;
            if matches!(self.s.get(j), Some(b'+' | b'-')) {
                j += 1;
            }
            if self.s.get(j).is_some_and(u8::is_ascii_digit) {
                float = true;
                self.i = j;
                while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            }
        }
        let lexeme = std::str::from_utf8(&self.s[start..self.i])?;
        if float {
            return Ok(Json::Float(lexeme.parse()?));
        }
        let digits = std::str::from_utf8(&self.s[int_start..int_end])?;
        if digits.len() > MAX_INT_DIGITS {
            bail!("integer with more than {MAX_INT_DIGITS} digits");
        }
        Ok(Json::Int(if neg && digits != "0" { format!("-{digits}") } else { digits.to_string() }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_print_as_python() {
        for (x, s) in [
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (9999999999999998.0, "9999999999999998.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e300, "1.5e+300"),
            (-0.0, "-0.0"),
            (0.1, "0.1"),
            (123.456, "123.456"),
            (5e-324, "5e-324"),
            (2.5e-5, "2.5e-05"),
            (1234567890123456789.0, "1.2345678901234568e+18"),
            (100000.0, "100000.0"),
            (-7.5, "-7.5"),
        ] {
            assert_eq!(float_repr(x), s, "{x}");
        }
    }

    #[test]
    fn round_trips_as_python() {
        let v = parse(r#" {"b": [-0, 1E2, 1e400, NaN, -Infinity, 0.5e1, 12345678901234567890123], "a": "x\u00e9\ud83d\ude00\n\u0000", "b": true} "#).unwrap();
        assert_eq!(
            v.dumps(),
            "{\"b\": true, \"a\": \"xé😀\\n\\u0000\"}"
        );
        let v = parse(r#"[-0, 1E2, 1e400, NaN, -Infinity, 0.5e1, 12345678901234567890123, {}, []]"#).unwrap();
        assert_eq!(v.dumps(), "[0, 100.0, Infinity, NaN, -Infinity, 5.0, 12345678901234567890123, {}, []]");
        assert_eq!(parse("\"a\\u001f\\u007f\u{2028}\\\"\\\\/\\b\\f\\n\\r\\t\\u000b\"").unwrap().dumps(), "\"a\\u001f\u{7f}\u{2028}\\\"\\\\/\\b\\f\\n\\r\\t\\u000b\"");
        for bad in ["", "{", "[1,]", "{\"a\" 1}", "01", "1.", "\"\t\"", "nul", "[1] x", "\"\\ud800\""] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }
}
