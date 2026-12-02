//! A hand-written JSON reader and writer (Phase 10.3).
//!
//! The server reads and writes JSON on every request, and the CLI has been writing it by hand
//! since Phase 1. One parser covers both. It is deliberately small and dependency-free:
//!
//! * RFC 8259 grammar, strict on numbers (no leading `+`, no `NaN`, no trailing commas), lenient on
//!   structure depth (`MAX_DEPTH`, so a hostile body fails instead of overflowing the stack).
//! * Objects keep their **entry order** and duplicate keys as given, because the order of a
//!   response body and of an echoed `tools` schema is part of what a client sees.
//! * Strings are stored as Rust strings; the writer escapes what JSON requires to escape and passes
//!   valid UTF-8 through, so a response body is byte-stable.
//! * `parse` never panics and reports the byte offset of the problem.

use crate::{Error, Result};

const MAX_DEPTH: usize = 200;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    /// (key, value) in document order.
    Obj(Vec<(String, Json)>),
}

impl Json {
    // -----------------------------------------------------------------------------------------
    // reading
    // -----------------------------------------------------------------------------------------

    pub fn parse(text: &str) -> Result<Json> {
        let b = text.as_bytes();
        let mut p = Reader { b, i: 0 };
        p.skip_ws();
        let v = p.value(0)?;
        p.skip_ws();
        if p.i != b.len() {
            return Err(p.err("trailing characters"));
        }
        Ok(v)
    }

    /// [`Self::parse`] after [`strip_comments`] — the shape a config file is written in.
    ///
    /// A hand-edited file needs to say what each key means, and JSON has no comments. Rather than
    /// invent a second format (or stuff `_comment` keys into the data, which every reader would have
    /// to know to skip), a config file is read as JSON with `//` and `/* */` comments removed. The
    /// grammar itself stays strict: no trailing commas, no single quotes, no `NaN`. Anything that
    /// parses here parses with [`Self::parse`].
    pub fn parse_jsonc(text: &str) -> Result<Json> {
        Json::parse(&strip_comments(text))
    }

    /// Field lookup by exact key (last occurrence wins, as in a map).
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn has(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Follow a path of object keys and array indices, e.g. `at(&["message","content"])`.
    pub fn at(&self, path: &[&str]) -> Option<&Json> {
        let mut cur = self;
        for part in path {
            cur = match cur {
                Json::Obj(_) => cur.get(part)?,
                Json::Arr(items) => items.get(part.parse::<usize>().ok()?)?,
                _ => return None,
            };
        }
        Some(cur)
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Num(v) if v.fract() == 0.0 && v.abs() < 9.3e18 => Some(*v as i64),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        self.as_i64().and_then(|v| u32::try_from(v).ok())
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_i64().and_then(|v| usize::try_from(v).ok())
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }

    /// A string in any of the shapes a client may send for "some text": a string, or an array of
    /// `{type:"text", text:…}` parts (the typed-content form `/chat/completions` accepts).
    pub fn as_text(&self) -> Option<String> {
        match self {
            Json::Str(s) => Some(s.clone()),
            Json::Arr(parts) => {
                let mut out = Vec::new();
                for part in parts {
                    match part.get("type").and_then(|t| t.as_str()) {
                        Some("text") | None => {
                            let text = part
                                .get("text")
                                .and_then(|t| t.as_str())
                                .or_else(|| part.as_str())?;
                            out.push(text.to_string());
                        }
                        _ => return None, // a media part: the caller decides what to say about it
                    }
                }
                Some(out.join("\n"))
            }
            _ => None,
        }
    }

    /// A number or a numeric string (`"temperature": "0.7"` shows up in the wild).
    pub fn as_lenient_f64(&self) -> Option<f64> {
        self.as_f64()
            .or_else(|| self.as_str().and_then(|s| s.trim().parse().ok()))
    }

    // -----------------------------------------------------------------------------------------
    // writing
    // -----------------------------------------------------------------------------------------

    /// A compact document: no spaces, the order the value was built in. (`dump`, not
    /// `to_string`: `Display` for a JSON value would hide the quoting a wire format needs.)
    pub fn dump(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, None, 0);
        out
    }

    /// Two-space indented, for a human reading a debug dump.
    pub fn pretty(&self) -> String {
        let mut out = String::new();
        self.write(&mut out, Some("  "), 0);
        out
    }

    /// With `", "` / `": "` separators: the shape a Python `json.dumps` produces, which is what
    /// this checkpoint's chat template puts inside its `<tools>` block and inside a rendered tool
    /// call argument. Not a wire format — a template's.
    pub fn dump_spaced(&self) -> String {
        let mut out = String::new();
        self.write_spaced(&mut out);
        out
    }

    fn write_spaced(&self, out: &mut String) {
        match self {
            Json::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_spaced(out);
                }
                out.push(']');
            }
            Json::Obj(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_json_str(out, k);
                    out.push_str(": ");
                    v.write_spaced(out);
                }
                out.push('}');
            }
            other => other.write(out, None, 0),
        }
    }

    fn write(&self, out: &mut String, indent: Option<&str>, depth: usize) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Num(v) => {
                if v.fract() == 0.0 && v.abs() < 1e15 {
                    out.push_str(&(*v as i64).to_string());
                } else {
                    out.push_str(&format!("{v}"));
                }
            }
            Json::Str(s) => write_json_str(out, s),
            Json::Arr(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    nl_indent(out, indent, depth + 1);
                    item.write(out, indent, depth + 1);
                }
                nl_indent(out, indent, depth);
                out.push(']');
            }
            Json::Obj(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    nl_indent(out, indent, depth + 1);
                    write_json_str(out, k);
                    out.push(':');
                    if indent.is_some() {
                        out.push(' ');
                    }
                    v.write(out, indent, depth + 1);
                }
                nl_indent(out, indent, depth);
                out.push('}');
            }
        }
    }

    /// Build an object value from ordered key/value pairs.
    pub fn object<I, K, V>(entries: I) -> Json
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<Json>,
    {
        Json::Obj(entries.into_iter().map(|(k, v)| (k.into(), v.into())).collect())
    }
}

/// Remove `//` line comments and `/* */` block comments, leaving string literals alone (a path in a
/// config can contain `//`, and a comment can contain a quote). Line breaks inside a block comment are
/// kept, so a parse error still points at the right line. Comments inside a string are not comments:
/// `"http://x"` survives byte for byte.
pub fn strip_comments(text: &str) -> String {
    let b = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => {
                let start = i;
                i += 1;
                while i < b.len() {
                    match b[i] {
                        b'\\' => i += 2,
                        b'"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
                out.push_str(&text[start..i.min(b.len())]);
            }
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                    // Keep the line structure of the file: replacing the comment with spaces of the
                    // same shape means a syntax error after it still reports the line it is on.
                    out.push(if b[i] == b'\n' { '\n' } else { ' ' });
                    i += 1;
                }
                i = (i + 2).min(b.len());
            }
            c => {
                // Copy whole UTF-8 sequences; the byte's length says how many follow.
                let start = i;
                i += crate::text::utf8_len(c).max(1);
                out.push_str(&text[start..i.min(b.len())]);
            }
        }
    }
    out
}

fn nl_indent(out: &mut String, indent: Option<&str>, depth: usize) {
    if let Some(pad) = indent {
        out.push('\n');
        for _ in 0..depth {
            out.push_str(pad);
        }
    }
}

/// Escape the way JSON requires: control bytes as `\uXXXX` (with the short forms), quotes and
/// backslash, and everything else as UTF-8 as it came.
pub fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

impl From<&str> for Json {
    fn from(v: &str) -> Json {
        Json::Str(v.to_string())
    }
}
impl From<String> for Json {
    fn from(v: String) -> Json {
        Json::Str(v)
    }
}
impl From<bool> for Json {
    fn from(v: bool) -> Json {
        Json::Bool(v)
    }
}
impl From<i64> for Json {
    fn from(v: i64) -> Json {
        Json::Num(v as f64)
    }
}
impl From<u32> for Json {
    fn from(v: u32) -> Json {
        Json::Num(v as f64)
    }
}
impl From<usize> for Json {
    fn from(v: usize) -> Json {
        Json::Num(v as f64)
    }
}
impl From<f64> for Json {
    fn from(v: f64) -> Json {
        Json::Num(v)
    }
}
impl From<f32> for Json {
    fn from(v: f32) -> Json {
        Json::Num(v as f64)
    }
}
impl<T: Into<Json>> From<Vec<T>> for Json {
    fn from(v: Vec<T>) -> Json {
        Json::Arr(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(v: Option<T>) -> Json {
        match v {
            Some(v) => v.into(),
            None => Json::Null,
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn err(&self, what: &str) -> Error {
        Error::msg(format!("json: {what} at byte {}", self.i))
    }

    fn skip_ws(&mut self) {
        while let Some(&c) = self.b.get(self.i) {
            if c == b' ' || c == b'\t' || c == b'\n' || c == b'\r' {
                self.i += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn literal(&mut self, lit: &str) -> bool {
        if self.b[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            return true;
        }
        false
    }

    fn value(&mut self, depth: usize) -> Result<Json> {
        if depth > MAX_DEPTH {
            return Err(self.err("nested too deeply"));
        }
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') if self.literal("true") => Ok(Json::Bool(true)),
            Some(b'f') if self.literal("false") => Ok(Json::Bool(false)),
            Some(b'n') if self.literal("null") => Ok(Json::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            _ => Err(self.err("expected a value")),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json> {
        self.i += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Obj(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected an object key"));
            }
            let key = self.string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':'"));
            }
            self.i += 1;
            self.skip_ws();
            let v = self.value(depth + 1)?;
            entries.push((key, v));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(entries));
                }
                _ => return Err(self.err("expected ',' or '}'")),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(self.err("expected ',' or ']'")),
            }
        }
    }

    fn string(&mut self) -> Result<String> {
        self.i += 1; // '"'
        let mut out = String::new();
        loop {
            let c = match self.peek() {
                Some(c) => c,
                None => return Err(self.err("unterminated string")),
            };
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = self.peek().ok_or_else(|| self.err("bad escape"))?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => out.push(self.unicode_escape()?),
                        _ => return Err(self.err("bad escape")),
                    }
                }
                c if c < 0x20 => return Err(self.err("control character in string")),
                _ => {
                    // Copy the whole UTF-8 sequence the byte starts; invalid bytes pass through as
                    // replacement characters rather than failing the request.
                    let start = self.i - 1;
                    let n = crate::text::utf8_len(c);
                    let end = (start + n).min(self.b.len());
                    match std::str::from_utf8(&self.b[start..end]) {
                        Ok(s) if s.len() == n => {
                            out.push_str(s);
                            self.i = start + n;
                        }
                        _ => out.push('\u{FFFD}'),
                    }
                }
            }
        }
    }

    fn unicode_escape(&mut self) -> Result<char> {
        let hi = self.hex4()?;
        if (0xDC00..0xE000).contains(&hi) {
            return Err(self.err("lone low surrogate"));
        }
        let cp = if (0xD800..0xDC00).contains(&hi) {
            if self.peek() != Some(b'\\') || self.b.get(self.i + 1) != Some(&b'u') {
                return Err(self.err("lone high surrogate"));
            }
            self.i += 2;
            let lo = self.hex4()?;
            if !(0xDC00..0xE000).contains(&lo) {
                return Err(self.err("bad surrogate pair"));
            }
            0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
        } else {
            hi
        };
        char::from_u32(cp).ok_or_else(|| self.err("invalid codepoint"))
    }

    fn hex4(&mut self) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..4 {
            let c = self.peek().ok_or_else(|| self.err("bad \\u escape"))?;
            self.i += 1;
            let d = (c as char)
                .to_digit(16)
                .ok_or_else(|| self.err("bad \\u escape"))?;
            v = v * 16 + d;
        }
        Ok(v)
    }

    fn number(&mut self) -> Result<Json> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        let int_start = self.i;
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.i == int_start {
            return Err(self.err("bad number"));
        }
        if self.b[int_start] == b'0' && self.i > int_start + 1 {
            return Err(self.err("leading zero in number")); // RFC 8259: "01" is not a number
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            let frac_start = self.i;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == frac_start {
                return Err(self.err("bad number"));
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            let exp_start = self.i;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == exp_start {
                return Err(self.err("bad number exponent"));
            }
        }
        let text = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| self.err("bad number"))?;
        text.parse::<f64>()
            .map(Json::Num)
            .map_err(|_| self.err("bad number"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_request_shapes_the_server_sees() {
        let v = Json::parse(
            r#"{"model":"x","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]},
               {"role":"assistant","tool_calls":[{"id":"c1","function":{"name":"f","arguments":"{}"}}]}],
               "max_tokens":8,"temperature":0,"stream":true,"stop":["a","b"],"n":1}"#,
        )
        .unwrap();
        assert_eq!(v.get("model").and_then(|m| m.as_str()), Some("x"));
        assert_eq!(v.get("max_tokens").and_then(|m| m.as_u32()), Some(8));
        assert_eq!(v.get("temperature").and_then(|t| t.as_f64()), Some(0.0));
        assert_eq!(v.get("stream").and_then(|s| s.as_bool()), Some(true));
        assert_eq!(v.at(&["stop", "1"]).and_then(|s| s.as_str()), Some("b"));
        let msgs = v.get("messages").unwrap().as_arr().unwrap();
        assert_eq!(msgs[0].get("content").unwrap().as_text().as_deref(), Some("hi"));
        assert_eq!(
            msgs[1].at(&["tool_calls", "0", "function", "name"]).and_then(|n| n.as_str()),
            Some("f")
        );
        assert_eq!(v.get("n").and_then(|n| n.as_u32()), Some(1));
        assert_eq!(v.get("absent"), None);
    }

    #[test]
    fn round_trips_every_json_value() {
        let src = r#"{"a":[1,-2.5,1e3,true,false,null,{"b":"c\n\"d\t\u00e9\ud83d\ude00"}],"e":{}}"#;
        let v = Json::parse(src).unwrap();
        assert_eq!(Json::parse(&v.dump()).unwrap(), v);
        let back = Json::parse(&v.pretty()).unwrap();
        assert_eq!(back, v);
        // the escapes that matter, done the way JSON requires
        let s = Json::Str("q\"\u{1}\\tag\né😀".into());
        assert_eq!(s.dump(), "\"q\\\"\\u0001\\\\tag\\né😀\"");
    }

    #[test]
    fn rejects_malformed_input_with_a_position_and_never_panics() {
        for bad in [
            "", "{", "}", "[1,]", "{'a':1}", "{\"a\" 1}", "01", "+1", "1.", "1e", "tru", "\"a",
            "\"\\q\"", "\"\u{1}\"", "[1 2]", "{\"a\":1}}", "\"\\ud800x\"", "\"\\udc00\"",
        ] {
            let e = Json::parse(bad).unwrap_err();
            assert!(e.to_string().contains("byte"), "{bad}: {e}");
        }
        let deep = "[".repeat(500) + &"]".repeat(500);
        assert!(Json::parse(&deep).is_err());
    }

    #[test]
    fn objects_keep_their_order_and_duplicates() {
        let v = Json::parse(r#"{"b":1,"a":2,"b":3}"#).unwrap();
        let entries = v.as_obj().unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].0, "b");
        assert_eq!(v.get("b").unwrap().as_i64(), Some(3), "the last one answers get()");
        assert_eq!(v.dump(), r#"{"b":1,"a":2,"b":3}"#);
    }

    #[test]
    fn building_a_response_is_ordered_and_compact() {
        let body = Json::object([
            ("id", Json::from("chatcmpl-1")),
            ("choices", Json::from(vec![Json::object([("index", 0usize)])])),
            ("usage", Json::object([("total_tokens", 7u32)])),
        ]);
        assert_eq!(
            body.dump(),
            r#"{"id":"chatcmpl-1","choices":[{"index":0}],"usage":{"total_tokens":7}}"#
        );
    }

    #[test]
    fn lenient_number_and_text_forms() {
        assert_eq!(Json::parse("\"0.7\"").unwrap().as_lenient_f64(), Some(0.7));
        assert_eq!(
            Json::parse("[\"a\",{\"type\":\"text\",\"text\":\"b\"}]")
                .unwrap()
                .as_text()
                .as_deref(),
            Some("a\nb")
        );
        assert!(Json::parse("[{\"type\":\"image_url\"}]").unwrap().as_text().is_none());
    }
}
