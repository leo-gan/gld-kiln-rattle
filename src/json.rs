//! A small JSON reader for schemas, golden cases, and the generator.
//!
//! Object key order is the order of the text. Schema field order follows that
//! order, so the parser does not sort keys.

use std::fmt;
use std::ops::Index;

/// One JSON value. Numbers keep the literal so integer and float forms stay distinct.
#[derive(Clone, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Number(Num),
    String(String),
    Array(Vec<Json>),
    Object(Obj),
}

/// A JSON number, stored as the source literal.
#[derive(Clone, Debug)]
pub struct Num {
    raw: String,
}

/// A JSON object. Lookup is linear because schema objects are small.
#[derive(Clone, Debug)]
pub struct Obj {
    pairs: Vec<(String, Json)>,
}

impl Json {
    pub fn parse(text: &str) -> Result<Json, String> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            index: 0,
            depth: 0,
        };
        parser.skip();
        let value = parser.value()?;
        parser.skip();
        if parser.index != parser.bytes.len() {
            return Err("trailing json".into());
        }
        Ok(value)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(obj) => obj.get(key),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(text) => Some(text),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&Obj> {
        match self {
            Json::Object(obj) => Some(obj),
            _ => None,
        }
    }

    pub fn as_object_mut(&mut self) -> Option<&mut Obj> {
        match self {
            Json::Object(obj) => Some(obj),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Number(num) => num.as_i64(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Number(num) => num.as_u64(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(num) => num.as_f64(),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn from_i64(value: i64) -> Self {
        Json::Number(Num {
            raw: value.to_string(),
        })
    }

    pub fn from_u64(value: u64) -> Self {
        Json::Number(Num {
            raw: value.to_string(),
        })
    }

    pub fn from_f64(value: f64) -> Self {
        Json::Number(Num {
            raw: format!("{value:?}"),
        })
    }
}

impl Index<&str> for Json {
    type Output = Json;

    fn index(&self, key: &str) -> &Json {
        self.get(key).unwrap_or_else(|| panic!("missing {key}"))
    }
}

impl Index<&str> for Obj {
    type Output = Json;

    fn index(&self, key: &str) -> &Json {
        self.get(key).unwrap_or_else(|| panic!("missing {key}"))
    }
}

impl PartialEq for Json {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Json::Null, Json::Null) => true,
            (Json::Bool(a), Json::Bool(b)) => a == b,
            (Json::String(a), Json::String(b)) => a == b,
            (Json::Number(a), Json::Number(b)) => a.raw == b.raw,
            (Json::Array(a), Json::Array(b)) => a == b,
            (Json::Object(a), Json::Object(b)) => a.pairs == b.pairs,
            _ => false,
        }
    }
}

impl fmt::Display for Json {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Json::Null => f.write_str("null"),
            Json::Bool(value) => write!(f, "{value}"),
            Json::Number(num) => f.write_str(&num.raw),
            Json::String(text) => write!(f, "{text:?}"),
            Json::Array(items) => {
                f.write_str("[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{item}")?;
                }
                f.write_str("]")
            }
            Json::Object(obj) => {
                f.write_str("{")?;
                for (i, (key, value)) in obj.pairs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{key:?}: {value}")?;
                }
                f.write_str("}")
            }
        }
    }
}

impl Num {
    fn as_i64(&self) -> Option<i64> {
        if self.raw.contains(['.', 'e', 'E']) {
            return None;
        }
        self.raw.parse().ok()
    }

    fn as_u64(&self) -> Option<u64> {
        if self.raw.contains(['.', 'e', 'E']) || self.raw.starts_with('-') {
            return None;
        }
        self.raw.parse().ok()
    }

    fn as_f64(&self) -> Option<f64> {
        self.raw.parse().ok()
    }
}

impl Obj {
    pub fn new() -> Self {
        Self { pairs: Vec::new() }
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        self.pairs
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    pub fn insert(&mut self, key: String, value: Json) {
        if let Some((_, slot)) = self.pairs.iter_mut().find(|(name, _)| *name == key) {
            *slot = value;
        } else {
            self.pairs.push((key, value));
        }
    }
}

impl Default for Obj {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> IntoIterator for &'a Obj {
    type Item = (&'a String, &'a Json);
    type IntoIter = ObjIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        ObjIter {
            pairs: &self.pairs,
            index: 0,
        }
    }
}

pub struct ObjIter<'a> {
    pairs: &'a [(String, Json)],
    index: usize,
}

impl<'a> Iterator for ObjIter<'a> {
    type Item = (&'a String, &'a Json);

    fn next(&mut self) -> Option<Self::Item> {
        let pair = self.pairs.get(self.index)?;
        self.index += 1;
        Some((&pair.0, &pair.1))
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    index: usize,
    depth: u32,
}

impl<'a> Parser<'a> {
    fn value(&mut self) -> Result<Json, String> {
        if self.depth > 128 {
            return Err("json too deep".into());
        }
        self.depth += 1;
        let parsed = match self.peek() {
            Some(b'n') => self.literal(b"null", Json::Null),
            Some(b't') => self.literal(b"true", Json::Bool(true)),
            Some(b'f') => self.literal(b"false", Json::Bool(false)),
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'[') => self.array(),
            Some(b'{') => self.object(),
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            _ => Err("bad json".into()),
        };
        self.depth -= 1;
        parsed
    }

    fn literal(&mut self, text: &[u8], value: Json) -> Result<Json, String> {
        if self.bytes[self.index..].starts_with(text) {
            self.index += text.len();
            Ok(value)
        } else {
            Err("bad json literal".into())
        }
    }

    fn array(&mut self) -> Result<Json, String> {
        self.bump(b'[')?;
        let mut items = Vec::new();
        self.skip();
        if self.peek() == Some(b']') {
            self.index += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.skip();
            match self.peek() {
                Some(b',') => {
                    self.index += 1;
                    self.skip();
                }
                Some(b']') => {
                    self.index += 1;
                    break;
                }
                _ => return Err("bad json array".into()),
            }
        }
        Ok(Json::Array(items))
    }

    fn object(&mut self) -> Result<Json, String> {
        self.bump(b'{')?;
        let mut pairs = Vec::new();
        self.skip();
        if self.peek() == Some(b'}') {
            self.index += 1;
            return Ok(Json::Object(Obj { pairs }));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err("json key".into());
            }
            let key = self.string()?;
            self.skip();
            self.bump(b':')?;
            self.skip();
            pairs.push((key, self.value()?));
            self.skip();
            match self.peek() {
                Some(b',') => {
                    self.index += 1;
                    self.skip();
                }
                Some(b'}') => {
                    self.index += 1;
                    break;
                }
                _ => return Err("bad json object".into()),
            }
        }
        Ok(Json::Object(Obj { pairs }))
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.index;
        if self.peek() == Some(b'-') {
            self.index += 1;
        }
        if self.peek() == Some(b'0') {
            self.index += 1;
        } else if matches!(self.peek(), Some(b'1'..=b'9')) {
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.index += 1;
            }
        } else {
            return Err("bad json number".into());
        }
        if self.peek() == Some(b'.') {
            self.index += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("bad json fraction".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.index += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.index += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.index += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("bad json exponent".into());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.index += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.index])
            .map_err(|_| "bad json number".to_string())?
            .to_string();
        Ok(Json::Number(Num { raw }))
    }

    fn string(&mut self) -> Result<String, String> {
        self.bump(b'"')?;
        let mut out = String::new();
        while let Some(byte) = self.peek() {
            match byte {
                b'"' => {
                    self.index += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.index += 1;
                    let esc = self.peek().ok_or("bad json escape")?;
                    self.index += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => out.push(self.u_escape()?),
                        _ => return Err("bad json escape".into()),
                    }
                }
                0x00..=0x1f => return Err("raw control in json string".into()),
                _ => {
                    let rest = std::str::from_utf8(&self.bytes[self.index..])
                        .map_err(|_| "bad utf8".to_string())?;
                    let ch = rest.chars().next().ok_or("bad utf8")?;
                    out.push(ch);
                    self.index += ch.len_utf8();
                }
            }
        }
        Err("unterminated json string".into())
    }

    fn skip(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.index += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.index).copied()
    }

    fn u_escape(&mut self) -> Result<char, String> {
        let code = self.hex4()?;
        if (0xD800..=0xDBFF).contains(&code) {
            if self.peek() != Some(b'\\') {
                return Err("bad json surrogate".into());
            }
            self.index += 1;
            if self.peek() != Some(b'u') {
                return Err("bad json surrogate".into());
            }
            self.index += 1;
            let low = self.hex4()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err("bad json surrogate".into());
            }
            let unit = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
            return char::from_u32(unit).ok_or_else(|| "bad json unicode".to_string());
        }
        if (0xDC00..=0xDFFF).contains(&code) {
            return Err("bad json surrogate".into());
        }
        char::from_u32(code).ok_or_else(|| "bad json unicode".to_string())
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut code = 0u32;
        for _ in 0..4 {
            let hex = self.peek().ok_or("bad json unicode")?;
            self.index += 1;
            code = (code << 4) | u32::from(hex_digit(hex).ok_or("bad json unicode")?);
        }
        Ok(code)
    }

    fn bump(&mut self, want: u8) -> Result<(), String> {
        if self.peek() == Some(want) {
            self.index += 1;
            Ok(())
        } else {
            Err("bad json".into())
        }
    }
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
