//! `sn serve` — the transport half of the OpenAI-compatible surface (Phase 10.3).
//!
//! This crate knows about HTTP and nothing about inference: it parses a request, calls the same
//! `sn-core` functions the CLI calls, and writes a response. Keeping the split honest is the point —
//! a served token and a token printed by `sn run` come from the same code path, so a difference
//! between the two is a bug rather than a feature of a second implementation.
//!
//! What is here: the endpoints that need no generation (`/health`, `/models`, `/props`,
//! `/tokenize`, `/detokenize`, `/apply-template`). What is deliberately absent: chat and completion
//! generation, which need the request semantics of Phase 10.4 (stop ids, samplers, logprobs) and
//! answer 501 with a pointer until then; CORS, API keys and chunked transfer, which the local
//! clients this phase is built for do not require.
//!
//! Two conventions come from the reference server rather than from OpenAI:
//!
//! * errors are `{"error": {"message", "type", "code"}}`, and a request the template refuses is a
//!   400 whose `message` is the reference's own text (`sn_core::chat::ChatError::message`);
//! * `/tokenize` and `/detokenize` are unversioned (they are llama.cpp's, not OpenAI's) and answer
//!   the shape `llama-server` answers, because that is what pi's provider calls.

use sn_core::bpe::Tokenizer;
use sn_core::chat;
use sn_core::json::Json;

pub mod gen;

/// Everything the routes need to know that is not the tokenizer: what to call the model in
/// `/models`, and the context the client is told about in `/props`.
#[derive(Clone, Debug)]
pub struct Info {
    pub id: String,
    pub n_vocab: u32,
    pub n_ctx: u32,
    pub n_train_ctx: u32,
    pub add_bos: bool,
    pub eos_ids: Vec<u32>,
    pub generated: String,
    /// `--api-key`, repeatable. Empty means no key is asked for; `/health` is always exempt.
    pub api_keys: Vec<String>,
    /// `--cors`: send the CORS headers (and answer `OPTIONS`). Off by default, as in the reference,
    /// because a server on a shared host that answers `*` hands the box to any page the operator
    /// opens in a browser.
    pub cors: bool,
    /// `--parallel`: the captured `n_seq` capacity, reported by `/props`.
    pub parallel: usize,
    /// The sampling parameters a request that names none runs with (`nova.json`'s `sampling`
    /// section). Built-in defaults are greedy, so a server with no config file behaves exactly as it
    /// did before there was one.
    pub defaults: sn_core::sampler::Params,
}

#[derive(Clone, Debug)]
pub struct Response {
    pub status: u16,
    pub body: Vec<u8>,
    /// Whether `header()` adds the CORS lines. The dispatcher sets it from `Info`.
    pub cors: bool,
}

impl Response {
    pub fn json(status: u16, body: Json) -> Response {
        Response {
            status,
            body: body.dump().into_bytes(),
            cors: false,
        }
    }
    pub fn text(status: u16, body: &str) -> Response {
        Response {
            status,
            body: body.as_bytes().to_vec(),
            cors: false,
        }
    }
    /// The envelope every OpenAI client parses. `type` is the machine-readable half: a client
    /// branches on `invalid_request_error` versus `server_error`, not on the message.
    pub fn error(status: u16, kind: &str, message: impl AsRef<str>) -> Response {
        Response::json(
            status,
            Json::Obj(vec![(
                "error".into(),
                Json::Obj(vec![
                    ("message".into(), Json::Str(message.as_ref().to_string())),
                    ("type".into(), Json::Str(kind.into())),
                    ("param".into(), Json::Null),
                    ("code".into(), Json::Null),
                ]),
            )]),
        )
    }
    pub fn header(&self) -> String {
        let (reason, ctype) = match self.status {
            200 => ("OK", "application/json; charset=utf-8"),
            204 => ("No Content", "text/plain; charset=utf-8"),
            400 => ("Bad Request", "application/json; charset=utf-8"),
            401 => ("Unauthorized", "application/json; charset=utf-8"),
            403 => ("Forbidden", "application/json; charset=utf-8"),
            404 => ("Not Found", "application/json; charset=utf-8"),
            405 => ("Method Not Allowed", "application/json; charset=utf-8"),
            501 => ("Not Implemented", "application/json; charset=utf-8"),
            503 => ("Service Unavailable", "application/json; charset=utf-8"),
            _ => ("Internal Server Error", "application/json; charset=utf-8"),
        };
        let text = matches!(self.status, 200) && self.body.first() == Some(&b'O');
        let cors = if self.cors {
            "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: content-type, authorization, x-api-key\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        } else {
            ""
        };
        format!(
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\n{cors}Content-Length: {}\r\n\r\n",
            self.status,
            reason,
            if text || self.status == 204 { "text/plain; charset=utf-8" } else { ctype },
            self.body.len()
        )
    }
}

/// A parsed request: method, path without the query, the query pairs, and the body.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: String,
    pub path: String,
    pub query: Vec<(String, String)>,
    /// Lower-cased header name to value. Kept because a request carries meaning in them: the API key,
    /// `Connection: close`, and the session header all live there.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    pub fn query_value(&self, key: &str) -> Option<&str> {
        self.query
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
    /// The body as JSON. A body that is not a JSON document is a 400 in the reference server too.
    pub fn json(&self) -> std::result::Result<Json, String> {
        if self.body.is_empty() {
            return Ok(Json::Obj(Vec::new()));
        }
        Json::parse(std::str::from_utf8(&self.body).map_err(|_| "body is not valid UTF-8")?)
            .map_err(|e| e.to_string())
    }
}

/// Parse a request out of a buffer that holds the whole thing (headers and body). Returns `None`
/// while the bytes are still incomplete, which is how the caller knows to keep reading.
pub fn parse(raw: &[u8]) -> Option<std::result::Result<Request, String>> {
    let end = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = std::str::from_utf8(&raw[..end]).map_err(|e| e.to_string()).ok()?;
    let mut lines = head.lines();
    let request_line = match lines.next() {
        Some(l) => l,
        None => return Some(Err("empty request".into())),
    };
    let mut parts = request_line.split_whitespace();
    let (method, target) = match (parts.next(), parts.next()) {
        (Some(m), Some(t)) => (m.to_string(), t.to_string()),
        _ => return Some(Err("malformed request line".into())),
    };
    let mut headers = Vec::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.push((
                k.trim().to_ascii_lowercase(),
                v.trim().to_string(),
            ));
        }
    }
    let len: usize = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0);
    let have = raw.len() - (end + 4);
    if have < len {
        return None;
    }
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (
            p.to_string(),
            q.split('&')
                .filter(|s| !s.is_empty())
                .map(|s| {
                    let (k, v) = s.split_once('=').unwrap_or((s, ""));
                    (k.to_string(), v.to_string())
                })
                .collect(),
        ),
        None => (target.clone(), Vec::new()),
    };
    Some(Ok(Request {
        method,
        path,
        query,
        headers,
        body: raw[end + 4..end + 4 + len].to_vec(),
    }))
}

fn model_list(info: &Info) -> Json {
    Json::Obj(vec![
        ("object".into(), Json::Str("list".into())),
        (
            "data".into(),
            Json::Arr(vec![Json::Obj(vec![
                ("id".into(), Json::Str(info.id.clone())),
                ("object".into(), Json::Str("model".into())),
                ("created".into(), Json::Num(0.0)),
                ("owned_by".into(), Json::Str("super nova".into())),
                ("meta".into(), Json::object::<Vec<(String, Json)>, String, Json>(vec![
                    ("n_vocab".into(), Json::Num(info.n_vocab as f64)),
                    ("n_ctx".into(), Json::Num(info.n_ctx as f64)),
                    ("path".into(), Json::Str(info.id.clone())),
                ])),
            ])]),
        ),
    ])
}

/// llama.cpp tells the client how the served model behaves so the client can decide what to send;
/// the field names are the reference's, and `llama_chat_apply_template: null` is what tells a client
/// "use your own template" — which for us is wrong, so the name is present and the value says what
/// is actually available.
fn props(info: &Info) -> Json {
    Json::object::<Vec<(String, Json)>, String, Json>(vec![
        ("llama_chat_apply_template".into(), Json::Str("internal".into())),
        ("desc".into(), Json::Null),
        ("tokenizerchatml".into(), Json::Bool(true)),
        ("add_bos_token".into(), Json::Bool(info.add_bos)),
        ("postfix_prompt".into(), Json::Bool(false)),
        ("prompts".into(), Json::Null),
        ("vocab".into(), Json::Null),
        ("n_ctx".into(), Json::Num(info.n_ctx as f64)),
        ("n_ctx_train".into(), Json::Num(info.n_train_ctx as f64)),
        ("eos".into(), Json::Arr(info.eos_ids.iter().map(|i| Json::Num(*i as f64)).collect())),
        ("generated".into(), Json::Str(info.generated.clone())),
    ])
}

fn tokenize(info: &Info, tok: &Tokenizer, body: &Json) -> Response {
    let add_special = body
        .get("add_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(info.add_bos);
    if body.get("inverse").and_then(|v| v.as_bool()) == Some(true) {
        // The inverse direction: ids in the `content` field, text out. llama.cpp accepts either a
        // string of space-separated ids or an array.
        let ids: Vec<u32> = match body.get("content") {
            Some(Json::Arr(items)) => items.iter().filter_map(|i| i.as_u32()).collect(),
            Some(Json::Str(s)) => s.split_whitespace().filter_map(|w| w.parse().ok()).collect(),
            _ => return Response::error(400, "invalid_request_error", "inverse tokenize needs content as ids"),
        };
        let text = String::from_utf8_lossy(&tok.decode(&ids)).into_owned();
        return Response::json(
            200,
            Json::object::<Vec<(String, Json)>, String, Json>(vec![
                ("content".into(), Json::Str(text)),
                ("tokens".into(), Json::Arr(ids.iter().map(|i| Json::Num(*i as f64)).collect())),
                ("n_tokens".into(), Json::Num(ids.len() as f64)),
            ]),
        );
    }
    let text = match body.get("content") {
        Some(Json::Str(s)) => s.clone(),
        Some(Json::Arr(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<String>(),
        _ => {
            return Response::error(400, "invalid_request_error", "tokenize: content is required")
        }
    };
    // parse_special tracks the OpenAI `parse_special`-style flag; the reference's own default is to
    // treat the marker pieces as tokens, and `no_special` turns that off.
    let parse_special = body
        .get("no_special")
        .and_then(|v| v.as_bool())
        .map(|b| !b)
        .unwrap_or(true);
    let ids = tok.encode(text.as_bytes(), parse_special, add_special);
    Response::json(
        200,
        Json::object::<Vec<(String, Json)>, String, Json>(vec![
            ("tokens".into(), Json::Arr(ids.iter().map(|i| Json::Num(*i as f64)).collect())),
            ("tokens_parts".into(), Json::Arr(ids.iter().map(|i| String::from_utf8_lossy(&tok.decode(&[*i])).into_owned()).map(Json::Str).collect())),
            ("n_tokens".into(), Json::Num(ids.len() as f64)),
        ]),
    )
}

fn detokenize(tok: &Tokenizer, body: &Json) -> Response {
    let ids: Vec<u32> = match body.get("tokens") {
        Some(Json::Arr(items)) => items.iter().filter_map(|i| i.as_u32()).collect(),
        _ => return Response::error(400, "invalid_request_error", "detokenize: tokens is required"),
    };
    Response::json(
        200,
        Json::object::<Vec<(String, Json)>, String, Json>(vec![(
            "content".into(),
            Json::Str(String::from_utf8_lossy(&tok.decode(&ids)).into_owned()),
        )]),
    )
}

/// The template on its own, with no generation: what `openai`'s `apply_chat_template` and every
/// chat-client debug view call. This is the endpoint that lets the 10.2 gate be run against a live
/// server as well as against the frozen corpus.
fn apply_template(body: &Json) -> Response {
    if !body.has("messages") {
        return Response::error(400, "invalid_request_error", "apply-template: messages is required");
    }
    match chat::render_request(body) {
        Ok(prompt) => Response::json(
            200,
            Json::object::<Vec<(String, Json)>, String, Json>(vec![(
                "prompt".into(),
                Json::Str(prompt),
            )]),
        ),
        Err(e) => Response::error(400, "invalid_request_error", e.to_string()),
    }
}

/// Token counting without generation: the same template rendering as the chat route, and nothing
/// else — which is exactly what it is for, and why it is free once 10.1 and 10.2 exist.
fn input_tokens(info: &Info, tok: &Tokenizer, body: &Json) -> Response {
    let prompt = match chat::render_request(body) {
        Ok(p) => p,
        Err(e) => return Response::error(400, "invalid_request_error", e.to_string()),
    };
    let ids = tok.encode(prompt.as_bytes(), true, false);
    Response::json(
        200,
        Json::object::<Vec<(String, Json)>, String, Json>(vec![
            ("object".into(), Json::Str("response.input_tokens".into())),
            ("input_tokens".into(), Json::Num(ids.len() as f64)),
            ("token_count".into(), Json::Num(ids.len() as f64)),
            ("max_tokens".into(), Json::Num(info.n_ctx as f64)),
        ]),
    )
}

fn not_generated(path: &str) -> Response {
    Response::error(
        501,
        "server_error",
        format!(
            "{path}: generation is not served yet; the engine request semantics it needs are Phase 10.4 \
             (stop ids, samplers, logprobs)"
        ),
    )
}

/// One request, one response. The caller owns the socket.
pub fn handle(info: &Info, tok: &Tokenizer, req: &Request) -> Response {
    let get = req.method == "GET";
    let post = req.method == "POST" || req.method == "PUT";
    let path = req.path.as_str();
    let body = match req.json() {
        Ok(b) => b,
        Err(e) => return Response::error(400, "invalid_request_error", format!("invalid JSON body: {e}")),
    };
    match path {
        "/health" if get || post => {
            // llama-server answers the literal "OK"; a health check parses the body, not the status.
            Response::text(200, "OK")
        }
        "/models" | "/v1/models" if get || post => Response::json(200, model_list(info)),
        "/props" | "/api/props" if get || post => Response::json(200, props(info)),
        "/tokenize" if post => tokenize(info, tok, &body),
        "/detokenize" if post => detokenize(tok, &body),
        "/apply-template" | "/v1/apply-template" | "/api/apply-template" if post => apply_template(&body),
        p if post && gen::is_generation_route(p) => not_generated(p),
        "/v1/chat/completions/input_tokens" | "/v1/responses/input_tokens" if post => {
            input_tokens(info, tok, &body)
        }
        _ => Response::error(
            404,
            "invalid_request_error",
            format!("no such endpoint: {} {path}", req.method),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(method: &str, path: &str, body: &str) -> Vec<u8> {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    #[test]
    fn a_request_is_parsed_or_marked_incomplete() {
        let r = parse(&raw("POST", "/tokenize?a=1", r#"{"content":"hi"}"#)).unwrap().unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str()), ("POST", "/tokenize"));
        assert_eq!(r.query_value("a"), Some("1"));
        assert_eq!(std::str::from_utf8(&r.body).unwrap(), r#"{"content":"hi"}"#);
        // Half a body is not an error, it is "read more".
        let part = raw("POST", "/x", r#"{"content":"hello world"}"#);
        assert!(parse(&part[..part.len() - 3]).is_none());
        assert!(parse(b"not http").is_none() || parse(b"not http\r\n\r\n").is_some());
    }

    #[test]
    fn the_error_envelope_is_the_one_openai_clients_parse() {
        let r = Response::error(400, "invalid_request_error", "nope");
        let j = Json::parse(std::str::from_utf8(&r.body).unwrap()).unwrap();
        assert_eq!(r.status, 400);
        assert_eq!(j.at(&["error", "type"]).and_then(|v| v.as_str()), Some("invalid_request_error"));
        assert_eq!(j.at(&["error", "message"]).and_then(|v| v.as_str()), Some("nope"));
        assert!(j.at(&["error", "param"]).map(|v| v.is_null()).unwrap());
    }
}
