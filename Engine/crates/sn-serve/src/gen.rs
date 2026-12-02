//! The generation half of the served surface (Phase 10.3's Tier A routes, driven by 10.4's engine).
//!
//! Everything here is request semantics: read the JSON, decide what the request is asking for, hand a
//! resolved request to the engine, and spell the answer the way `llama-server` spells it. It knows
//! nothing about kernels — the engine arrives as the [`Engine`] trait — which is what makes the wire
//! behaviour testable without a GPU (`tests/served_completion.rs` drives all of it with a scripted
//! engine).
//!
//! Three rules shape the file:
//!
//! * **The contract is llama.cpp's.** Field names, aliases, which bad values are a 400 versus
//!   ignored, the error `type` strings, the `timings` object: taken from the reference, because
//!   clients branch on those and not on our taste.
//! * **The response is written, not returned.** SSE has to reach the socket as it is produced, so the
//!   entry point is [`dispatch`]: it writes the status line, the headers and each chunk through a
//!   caller-supplied sink. A plain JSON answer goes out the same way, so keep-alive is a loop around
//!   one function and there is exactly one place that decides how bytes reach a client.
//! * **The engine streams raw text; this file decides what it means.** The engine reports the whole
//!   completion decoded so far and [`sn_core::chat::ReplyStream`] re-splits it into reasoning,
//!   content and calls. That is deliberate: an incremental tag matcher inside the engine is where a
//!   half-seen marker leaks into an answer, and the engine has enough to do.

use sn_core::bpe::Tokenizer;
use sn_core::chat::{self, Reply, ReplyStream};
use sn_core::json::Json;
use sn_core::sampler::Params;

use crate::{Info, Request, Response};

/// The OpenAI routes, so `lib.rs` can answer them with a 501 when no engine is attached.
pub const GENERATION_ROUTES: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/completion",
    "/completions",
    "/state/save",
    "/state/load",
];

pub fn is_generation_route(path: &str) -> bool {
    GENERATION_ROUTES.contains(&path)
}

// ---------------------------------------------------------------------------------------------
// the boundary with the engine
// ---------------------------------------------------------------------------------------------

/// A failure that happens after the request was understood: the window is full, a state file came
/// from another model, the grammar did not parse. It carries the HTTP shape because "the engine
/// refused" and "your prompt is too long" are different answers to a client.
#[derive(Clone, Debug)]
pub struct GenError {
    pub status: u16,
    pub kind: &'static str,
    pub message: String,
}

impl GenError {
    pub fn new(status: u16, kind: &'static str, message: impl Into<String>) -> GenError {
        GenError { status, kind, message: message.into() }
    }
    pub fn response(&self) -> Response {
        Response::error(self.status, self.kind, &self.message)
    }
}

/// Why the completion ended, in OpenAI's words. `"content_filter"` and `"function_call"` are never
/// emitted: the first would be a claim about a filter that does not exist, the second is the legacy
/// spelling of `tool_calls`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Finish {
    #[default]
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    pub fn as_str(&self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

/// One generation request, fully resolved: the prompt is already tokens, the sampler parameters are
/// parsed and ranged, the stop rules are merged (the request's `stop` plus the template's end-of-turn
/// spelling), and the grammar is already GBNF text.
#[derive(Clone, Debug)]
pub struct GenRequest {
    pub ids: Vec<u32>,
    /// The length of the *conversation* inside `ids`, generation opener excluded, when that is
    /// shorter than `ids` (see `sn_core::chat::render_conversation`). An engine that can snapshot
    /// state mid-prompt uses it as the boundary the next turn is guaranteed to share; `None` means
    /// the whole prompt is the only boundary it has.
    pub conversation_len: Option<usize>,
    /// Token budget. The reference's "absent or negative" becomes `n_ctx - prompt_len` here, so an
    /// engine never has to model what an open-ended request means.
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub eos: Vec<u32>,
    pub params: Params,
    /// `logprobs: true` — the response must carry a `logprobs` object. The pairs themselves come from
    /// `params.n_probs`.
    pub want_logprobs: bool,
    /// The grammar to constrain decoding with, as GBNF. `None` is the unconstrained path, which is
    /// the one that keeps the engine's "one launch, zero syncs" invariant.
    pub grammar: Option<String>,
    /// The session to run on, if the request named one. Same key ⇒ same cache, so a multi-turn
    /// conversation pays prefill only for its new turn.
    pub session: Option<String>,
}

/// What the engine produced. `text` is the raw completion — framing included, because reading the
/// framing is this file's job and not the engine's.
#[derive(Clone, Debug, Default)]
pub struct GenReport {
    pub text: String,
    /// The generated ids, for naming a token in a `logprobs` entry.
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    /// Of those, how many the engine did not prefill (prefix reuse). Reported honestly as
    /// `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`.
    pub cached_tokens: usize,
    pub logprobs: Vec<f32>,
    pub top_logprobs: Vec<Vec<(u32, f32)>>,
    pub prompt_ms: f64,
    pub predicted_ms: f64,
    pub finish: Finish,
}

impl GenReport {
    pub fn completion_tokens(&self) -> usize {
        self.token_ids.len()
    }
}

/// What a request is doing, reported *while* it happens.
///
/// A served request has three phases a client can otherwise not tell apart: prefill (which on a long
/// prompt is seconds of complete silence on the wire), decode, and a tool call — whose tokens are the
/// most expensive to a client, because it is waiting for a tool, not for prose. `sn serve` renders
/// these on the terminal (`[prefill]`, `[decode]`, `[tool]`, with t/s) because "is it working, and how
/// fast" is otherwise answerable only from the response body, after the fact.
///
/// Two sources, one renderer: the engine reports the cache and token phases, this file reports the ones
/// that only the framing parser can know (reasoning, calls).
#[derive(Clone, Debug, PartialEq)]
pub enum Phase {
    /// The prompt is about to be prefilled.
    Prefill { tokens: usize },
    /// …and it is done: `cached` of those tokens were already in the session's cache.
    Prefilled { tokens: usize, cached: usize, ms: f64 },
    /// A decode step completed: `n` tokens so far, `of` the request's budget.
    Decoding { n: usize, of: usize },
    /// The reasoning channel grew by these characters (a thinking model spends most of a turn here).
    Thinking { chars: usize },
    /// The answer channel grew by these characters.
    Content { chars: usize },
    /// The model started writing call `index` to `name`.
    Call { index: usize, name: String },
}

/// A phase sink that two owners can hold at once (the engine and the SSE writer), which is why it is a
/// handle and not a borrow.
#[derive(Clone)]
pub struct Status(std::rc::Rc<std::cell::RefCell<dyn FnMut(Phase)>>);

impl Status {
    pub fn new(f: impl FnMut(Phase) + 'static) -> Status {
        Status(std::rc::Rc::new(std::cell::RefCell::new(f)))
    }
    /// Nothing to report: a server with no terminal attached.
    pub fn quiet() -> Status {
        Status::new(|_| {})
    }
    pub fn phase(&self, p: Phase) {
        // Re-entrant on purpose: a renderer that reports a phase of its own must not deadlock.
        if let Ok(mut f) = self.0.try_borrow_mut() {
            (*f)(p);
        }
    }
}

/// What one generation may report to the outside: the decoded text as it grows, and the phases.
pub struct Feed<'a> {
    pub text: Option<&'a mut dyn FnMut(&str)>,
    pub status: Status,
}

/// The engine. `feed.text` is called with the whole completion decoded so far, each time it grows; it
/// is `None` for a non-streaming request, which lets an engine skip work it would throw away. The
/// engine that owns a cache also owns the truth about prefill, so it reports those phases itself.
pub trait Engine {
    fn run(&mut self, req: &GenRequest, feed: &mut Feed) -> Result<GenReport, GenError>;

    /// Phase 6's 32 k story, over HTTP: one file per session, KV and GDN together.
    fn save_state(&mut self, _session: &str, _path: &str) -> Result<Json, GenError> {
        Err(GenError::new(501, "not_supported_error", "this server does not serve /state"))
    }
    fn load_state(&mut self, _session: &str, _path: &str) -> Result<Json, GenError> {
        Err(GenError::new(501, "not_supported_error", "this server does not serve /state"))
    }
}

// ---------------------------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------------------------

/// One request, written to `write`. The return value is whether the connection may be reused.
pub fn dispatch(
    info: &Info,
    tok: &Tokenizer,
    req: &Request,
    gen: &mut dyn Engine,
    status: &Status,
    write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
) -> std::io::Result<bool> {
    let keep_alive = req.header("connection").map(|v| !v.eq_ignore_ascii_case("close")).unwrap_or(true);
    // In the order a client hits them: a CORS preflight carries no key, then the key, then the route.
    if req.method == "OPTIONS" {
        return send(write, &Response::text(204, ""), keep_alive, info);
    }
    if let Some(r) = check_key(info, req) {
        return send(write, &r, keep_alive, info);
    }
    let mut r = match req.path.as_str() {
        "/v1/chat/completions" if req.method == "POST" => {
            return chat_completion(info, tok, req, gen, status, write, keep_alive)
        }
        "/v1/completions" if req.method == "POST" => {
            return text_completion(info, tok, req, gen, status, write, keep_alive, false)
        }
        "/completion" | "/completions" if req.method == "POST" => {
            return text_completion(info, tok, req, gen, status, write, keep_alive, true)
        }
        "/state/save" | "/state/load" if req.method == "POST" => state(info, req, gen, keep_alive),
        _ => crate::handle(info, tok, req),
    };
    r.cors = info.cors;
    send(write, &r, keep_alive, info)
}

fn send(
    write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    r: &Response,
    keep_alive: bool,
    info: &Info,
) -> std::io::Result<bool> {
    let mut r = r.clone();
    r.cors = info.cors;
    write(r.header().as_bytes())?;
    write(&r.body)?;
    Ok(keep_alive)
}

/// `Authorization: Bearer k` or `X-Api-Key: k`. `/health` is exempt so a load balancer can poll
/// without a credential, as in the reference.
fn check_key(info: &Info, req: &Request) -> Option<Response> {
    if info.api_keys.is_empty() || req.path == "/health" || req.path == "/v1/health" {
        return None;
    }
    let sent = req
        .header("authorization")
        .map(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")).unwrap_or(v).trim().to_string())
        .or_else(|| req.header("x-api-key").map(|v| v.trim().to_string()))
        .unwrap_or_default();
    if info.api_keys.contains(&sent) {
        None
    } else {
        Some(Response::error(401, "authentication_error", "an API key is required"))
    }
}

// ---------------------------------------------------------------------------------------------
// the request half, shared by chat and text completions
// ---------------------------------------------------------------------------------------------

/// A request resolved to wire shape plus the fields the response has to echo back.
struct Req {
    gen: GenRequest,
    stream: bool,
    include_usage: bool,
    id: String,
    created: u64,
    alias: String,
    /// `/completion`'s `completion_probabilities`, which only the native route writes.
    native: bool,
}

fn bad(message: impl AsRef<str>) -> Response {
    Response::error(400, "invalid_request_error", message)
}

/// The shared half: budget, sampler parameters, stop rules, grammar, session key.
fn build(info: &Info, body: &Json, req: &Request, ids: Vec<u32>, is_chat: bool, native: bool) -> Result<Req, Response> {
    if let Some(n) = body.get("n").and_then(|v| v.as_i64()) {
        if n != 1 {
            // Answering one when asked for several is how a client quietly gets worse results than it
            // asked for, and never finds out.
            return Err(bad("n must be 1 (this server runs one completion per request)"));
        }
    }
    // The fields this server declines to implement, named rather than ignored: `suffix` and `echo`
    // change what the model is asked, `mirostat`/LoRA/`logit_bias` change what the sampler is.
    for name in ["suffix", "echo", "mirostat", "mirostat_tau", "mirostat_eta", "lora", "use_lora"] {
        if body.get(name).map(|v| !v.is_null()).unwrap_or(false) {
            return Err(Response::error(501, "not_supported_error", format!("{name} is not served")));
        }
    }
    if body.get("logit_bias").map(|v| !v.is_null()).unwrap_or(false) {
        return Err(Response::error(
            501,
            "not_supported_error",
            "logit_bias is not served: it wants the whole logits row on the host, which every other route avoids on purpose",
        ));
    }
    // The configured defaults are the starting point; every field the request names overwrites one.
    let mut params = sn_core::sampler::from_json_with(body, info.defaults).map_err(bad)?;
    let top = body.get("top_logprobs").and_then(|v| v.as_i64()).unwrap_or(0);
    if top > 20 {
        return Err(bad("top_logprobs must be <= 20"));
    }
    params.n_probs = params.n_probs.max(top as usize);
    let want_logprobs = body.get("logprobs").and_then(|v| v.as_bool()) == Some(true) || top > 0;
    // `stream_options.include_usage` is its own switch: usage in the last chunk only, because a usage
    // in every chunk is what OpenAI does not send and some SDKs assert on.
    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let max_tokens = budget(body, info.n_ctx as usize, ids.len())?;
    // The end-of-turn spelling is both an id (the engine stops before decoding it) and a stop string
    // (a model that writes the tag inside an ordinary token still ends its turn).
    let mut stop = chat::stop_ids(&[], &[]);
    for s in chat::stop_sequences(body) {
        if !stop.contains(&s) {
            stop.push(s);
        }
    }
    Ok(Req {
        gen: GenRequest {
            ids,
            conversation_len: None,
            max_tokens,
            stop,
            eos: eos_ids(info, body),
            params,
            want_logprobs,
            grammar: response_grammar(body)?,
            session: session_of(req, body),
        },
        stream,
        include_usage,
        id: new_id(if is_chat { "chatcmpl" } else { "cmpl" }),
        created: now(),
        alias: info.id.clone(),
        native,
    })
}

/// `max_tokens` / `max_completion_tokens` / `n_predict`. Absent or negative means "until the turn
/// ends", and a prompt with no room left is the reference's `exceed_context_size_error`.
fn budget(body: &Json, n_ctx: usize, prompt_len: usize) -> Result<usize, Response> {
    let mut asked = None;
    for name in ["max_tokens", "max_completion_tokens", "n_predict"] {
        if let Some(v) = body.get(name).and_then(|v| v.as_i64()) {
            asked = Some(v);
            break;
        }
    }
    let room = n_ctx.saturating_sub(prompt_len);
    if room == 0 {
        return Err(Response::error(
            400,
            "exceed_context_size_error",
            format!("the prompt is {prompt_len} tokens and the context is {n_ctx}: nothing is left to predict"),
        ));
    }
    Ok(match asked {
        Some(v) if v < 0 => room,
        Some(v) => (v as usize).min(room),
        None => room,
    })
}

/// The end-of-turn ids: the checkpoint's EOS, plus any the request names; `ignore_eos` turns the
/// rule off, which is what the reference's flag of the same name does.
fn eos_ids(info: &Info, body: &Json) -> Vec<u32> {
    if body.get("ignore_eos").and_then(|v| v.as_bool()) == Some(true) {
        return Vec::new();
    }
    let mut v = info.eos_ids.clone();
    if let Some(extra) = body.get("eos").and_then(|v| v.as_arr()) {
        v.extend(extra.iter().filter_map(|e| e.as_u32()));
    }
    v
}

/// `response_format` / `json_schema`, in both the flat and the wrapped spelling, into GBNF.
fn response_grammar(body: &Json) -> Result<Option<String>, Response> {
    if let Some(g) = body.get("grammar").and_then(|v| v.as_str()) {
        // A raw grammar is honoured only inside the subset the parser accepts — and it says so when
        // it is not, rather than quietly answering unconstrained.
        return match sn_core::grammar::Grammar::parse(g) {
            Ok(_) => Ok(Some(g.to_string())),
            Err(e) => Err(bad(format!("grammar: {e}"))),
        };
    }
    let rf = match body.get("response_format").or_else(|| body.get("json_schema")) {
        Some(v) if !v.is_null() => v,
        _ => return Ok(None),
    };
    let kind = rf.get("type").and_then(|v| v.as_str()).unwrap_or("json_object");
    // Both spellings in the wild: `{"type":"json_schema","schema":{…}}` and OpenAI's
    // `{"type":"json_schema","json_schema":{"name","strict","schema":{…}}}`.
    let schema = rf
        .get("schema")
        .cloned()
        .or_else(|| rf.get("json_schema").and_then(|j| j.get("schema")).cloned());
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(format!("{}root ::= json-value\n", sn_core::grammar::JSON_PRELUDE))),
        "json_schema" => match schema {
            Some(s) => sn_core::grammar::schema_grammar(&s.dump())
                .map(Some)
                .map_err(|e| bad(format!("response_format.json_schema: {e}"))),
            None => Err(bad("response_format type json_schema needs a schema")),
        },
        other => Err(bad(format!("response_format type {other:?} is not served"))),
    }
}

/// The session key: a SuperNova header, then the fields a client already sends for exactly this
/// purpose. Without one a request still runs — it just starts on a cold cache.
fn session_of(req: &Request, body: &Json) -> Option<String> {
    if let Some(h) = req.header("x-supernova-session").or_else(|| req.header("x-session-id")) {
        return Some(h.to_string());
    }
    ["session_id", "prompt_cache_key", "user", "safety_identifier"]
        .iter()
        .find_map(|k| body.get(k).and_then(|v| v.as_str()))
        .map(|s| s.to_string())
}

// ---------------------------------------------------------------------------------------------
// POST /v1/chat/completions
// ---------------------------------------------------------------------------------------------

fn chat_completion(
    info: &Info,
    tok: &Tokenizer,
    req: &Request,
    gen: &mut dyn Engine,
    status: &Status,
    write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    keep_alive: bool,
) -> std::io::Result<bool> {
    let body = match req.json() {
        Ok(b) => b,
        Err(e) => return send(write, &bad(format!("invalid JSON body: {e}")), keep_alive, info),
    };
    let prompt = match chat::render_request(&body) {
        Ok(p) => p,
        Err(e) => return send(write, &bad(e.to_string()), keep_alive, info),
    };
    let ids = tok.encode(prompt.as_bytes(), true, false);
    // The conversation prefix, measured in *this* tokenizer: only useful when the conversation really
    // is a prefix of the prompt (same template path), which is checked rather than assumed.
    let conversation_len = match chat::render_conversation(&body) {
        Ok(Some(conv)) => {
            let c = tok.encode(conv.as_bytes(), true, false);
            if !c.is_empty() && c.len() < ids.len() && ids[..c.len()] == c[..] {
                Some(c.len())
            } else {
                None
            }
        }
        Ok(None) => None,
        Err(_) => None,
    };
    let mut r = match build(info, &body, req, ids, true, false) {
        Ok(r) => r,
        Err(resp) => return send(write, &resp, keep_alive, info),
    };
    r.gen.conversation_len = conversation_len;
    if !r.stream {
        let mut feed = Feed { text: None, status: status.clone() };
        let report = match gen.run(&r.gen, &mut feed) {
            Ok(g) => g,
            Err(e) => return send(write, &e.response(), keep_alive, info),
        };
        let reply = chat::parse_reply(&report.text);
        // A non-streaming turn still gets reported to the terminal: what the model *did* was call a
        // tool is the first thing worth knowing about a finished agent turn.
        for (i, c) in reply.calls.iter().enumerate() {
            if !c.name.is_empty() {
                status.phase(Phase::Call { index: i, name: c.name.clone() });
            }
        }
        return send(write, &chat_json(info, tok, &r, &report, &reply), keep_alive, info);
    }
    // SSE. Headers and the role chunk go out before the engine has produced anything, which is what
    // makes a first-token latency visible to the client.
    write(sse_head(info).as_bytes())?;
    write(&chunked(format!("data: {}\n\n", first_chunk(&r).dump()).as_bytes()))?;
    let mut sse = Sse {
        info: info.clone(),
        r,
        stream: ReplyStream::new(),
        status: status.clone(),
    };
    let mut failed: Option<GenError> = None;
    let rgen = sse.r.gen.clone();
    {
        let mut on_text = |text: &str| {
            let bytes = sse.delta(text);
            if !bytes.is_empty() {
                let _ = write(&bytes);
            }
        };
        let mut feed = Feed { text: Some(&mut on_text), status: status.clone() };
        match gen.run(&rgen, &mut feed) {
            Ok(report) => {
                let reply = chat::parse_reply(&report.text);
                let tail = sse.tail(&report, &reply);
                let _ = write(&tail);
            }
            Err(e) => {
                // Mid-stream the envelope is gone, so the honest answer is a chunk that says so and a
                // closed stream — never a truncation that reads as `finish_reason: stop`.
                let j = Json::Obj(vec![(
                    "error".into(),
                    Json::Obj(vec![
                        ("message".into(), Json::Str(e.message.clone())),
                        ("type".into(), Json::Str(e.kind.to_string())),
                    ]),
                )]);
                let _ = write(&chunked(format!("data: {}\n\n", j.dump()).as_bytes()));
                failed = Some(e);
            }
        }
    }
    write(&chunked(b"data: [DONE]\n\n"))?;
    write(&chunked_end())?;
    // A stream that failed part way is not a conversation the client can trust.
    Ok(failed.is_none() && keep_alive)
}

// ---------------------------------------------------------------------------------------------
// POST /v1/completions and /completion
// ---------------------------------------------------------------------------------------------

// The same order a request is thought about: what it asks, on what model, with what engine, and then
// the two things that differ between the two spellings of this route (streaming and `content`).
#[allow(clippy::too_many_arguments)]
fn text_completion(
    info: &Info,
    tok: &Tokenizer,
    req: &Request,
    gen: &mut dyn Engine,
    status: &Status,
    write: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    keep_alive: bool,
    native: bool,
) -> std::io::Result<bool> {
    let body = match req.json() {
        Ok(b) => b,
        Err(e) => return send(write, &bad(format!("invalid JSON body: {e}")), keep_alive, info),
    };
    // `prompt` is a string, an array of strings, an array of token ids, or an array of arrays — the
    // pre-tokenised form eval harnesses send.
    let ids = match prompt_ids(&body, tok) {
        Ok(v) => v,
        Err(e) => return send(write, &bad(e), keep_alive, info),
    };
    if ids.is_empty() {
        return send(write, &bad("prompt is required"), keep_alive, info);
    }
    let r = match build(info, &body, req, ids, false, native) {
        Ok(r) => r,
        Err(resp) => return send(write, &resp, keep_alive, info),
    };
    if !r.stream {
        let mut feed = Feed { text: None, status: status.clone() };
        let report = match gen.run(&r.gen, &mut feed) {
            Ok(g) => g,
            Err(e) => return send(write, &e.response(), keep_alive, info),
        };
        return send(write, &text_json(info, tok, &r, &report), keep_alive, info);
    }
    // A streamed text completion. The reference spells a chunk `choices[0].text` — there is no `delta`
    // object on this route (`to_json_oaicompat`), and clients that read this route read that key.
    write(sse_head(info).as_bytes())?;
    let mut ts = TextStream {
        info,
        r: &r,
        stop: sn_core::stop::Stop::new(Vec::new(), &r.gen.stop),
        sent: 0,
        status: status.clone(),
    };
    let mut failed: Option<GenError> = None;
    let rgen = r.gen.clone();
    {
        let mut on_text = |text: &str| {
            let bytes = ts.delta(text);
            if !bytes.is_empty() {
                let _ = write(&bytes);
            }
        };
        let mut feed = Feed { text: Some(&mut on_text), status: status.clone() };
        match gen.run(&rgen, &mut feed) {
            Ok(report) => {
                let _ = write(&ts.tail(&report));
            }
            Err(e) => {
                let j = Json::Obj(vec![(
                    "error".into(),
                    Json::Obj(vec![
                        ("message".into(), Json::Str(e.message.clone())),
                        ("type".into(), Json::Str(e.kind.to_string())),
                    ]),
                )]);
                let _ = write(&chunked(format!("data: {}\n\n", j.dump()).as_bytes()));
                failed = Some(e);
            }
        }
    }
    write(&chunked(b"data: [DONE]\n\n"))?;
    write(&chunked_end())?;
    Ok(failed.is_none() && keep_alive)
}

fn prompt_ids(body: &Json, tok: &Tokenizer) -> Result<Vec<u32>, String> {
    let p = match body.get("prompt") {
        Some(p) if !p.is_null() => p,
        _ => return Ok(Vec::new()),
    };
    let add = |s: &str| tok.encode(s.as_bytes(), true, false);
    let out = match p {
        Json::Str(s) => add(s),
        Json::Arr(items) => {
            let mut out = Vec::new();
            for it in items {
                match it {
                    Json::Str(s) => out.extend(add(s)),
                    Json::Num(_) => out.push(it.as_u32().ok_or_else(|| "prompt id out of range".to_string())?),
                    Json::Arr(inner) => {
                        for i in inner {
                            out.push(i.as_u32().ok_or_else(|| "prompt id out of range".to_string())?);
                        }
                    }
                    _ => return Err("prompt items must be strings or token ids".into()),
                }
            }
            out
        }
        _ => return Err("prompt must be a string, an array of strings, or an array of token ids".into()),
    };
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// responses
// ---------------------------------------------------------------------------------------------

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// `chatcmpl-<hex>`: unique per response and nothing more — OpenAI's id is opaque, and clients only
/// compare or echo it.
fn new_id(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{t:08x}{:04x}", (n ^ std::process::id() as u64) & 0xffff)
}

fn usage(info: &Info, r: &GenReport) -> Json {
    let _ = info;
    let completion = r.completion_tokens();
    Json::object::<Vec<(String, Json)>, String, Json>(vec![
        ("prompt_tokens".into(), Json::Num(r.prompt_tokens as f64)),
        ("completion_tokens".into(), Json::Num(completion as f64)),
        ("total_tokens".into(), Json::Num((r.prompt_tokens + completion) as f64)),
        (
            "prompt_tokens_details".into(),
            Json::Obj(vec![("cached_tokens".into(), Json::Num(r.cached_tokens as f64))]),
        ),
    ])
}

/// llama.cpp's `timings`, with its field names: clients read these to show context pressure and
/// tokens/second rather than deriving them from `usage`.
fn timings(r: &GenReport) -> Json {
    let completion = r.completion_tokens();
    let per = |n: usize, ms: f64| -> (f64, f64) {
        if n == 0 || ms <= 0.0 {
            (0.0, 0.0)
        } else {
            (ms / n as f64, 1000.0 * n as f64 / ms)
        }
    };
    let (p_per, p_s) = per(r.prompt_tokens, r.prompt_ms);
    let (d_per, d_s) = per(completion, r.predicted_ms);
    Json::object::<Vec<(String, Json)>, String, Json>(vec![
        ("cache_n".into(), Json::Num(r.cached_tokens as f64)),
        ("prompt_n".into(), Json::Num(r.prompt_tokens.saturating_sub(r.cached_tokens) as f64)),
        ("prompt_ms".into(), Json::Num(r.prompt_ms)),
        ("prompt_per_token_ms".into(), Json::Num(p_per)),
        ("prompt_per_second".into(), Json::Num(p_s)),
        ("predicted_n".into(), Json::Num(completion as f64)),
        ("predicted_ms".into(), Json::Num(r.predicted_ms)),
        ("predicted_per_token_ms".into(), Json::Num(d_per)),
        ("predicted_per_second".into(), Json::Num(d_s)),
    ])
}

fn message_of(reply: &Reply) -> Json {
    let mut m: Vec<(String, Json)> = vec![("role".into(), Json::Str("assistant".into()))];
    // `content` is null when the turn said nothing and made calls — what OpenAI sends, and clients
    // branch on it.
    m.push((
        "content".into(),
        if reply.content.is_empty() && reply.has_calls() {
            Json::Null
        } else {
            Json::Str(reply.content.clone())
        },
    ));
    if let Some(rem) = &reply.reasoning {
        m.push(("reasoning_content".into(), Json::Str(rem.clone())));
    }
    if reply.has_calls() {
        let calls: Vec<Json> = reply
            .calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Json::Obj(vec![
                    ("id".into(), Json::Str(format!("call_{i}"))),
                    ("type".into(), Json::Str("function".into())),
                    (
                        "function".into(),
                        Json::Obj(vec![
                            ("name".into(), Json::Str(c.name.clone())),
                            ("arguments".into(), Json::Str(c.arguments.clone())),
                        ]),
                    ),
                ])
            })
            .collect();
        m.push(("tool_calls".into(), Json::Arr(calls)));
    }
    Json::Obj(m)
}

/// The `logprobs` object: one entry per generated token, named by decoding that id on its own.
fn logprobs_of(tok: &Tokenizer, report: &GenReport) -> Json {
    let piece = |id: u32| String::from_utf8_lossy(&tok.decode(&[id])).into_owned();
    let content: Vec<Json> = report
        .logprobs
        .iter()
        .enumerate()
        .map(|(i, lp)| {
            let mut o: Vec<(String, Json)> = vec![(
                "token".into(),
                Json::Str(report.token_ids.get(i).copied().map(piece).unwrap_or_default()),
            )];
            o.push(("bytes".into(), Json::Arr(Vec::new())));
            o.push(("logprob".into(), Json::Num(*lp as f64)));
            if let Some(pairs) = report.top_logprobs.get(i) {
                o.push((
                    "top_logprobs".into(),
                    Json::Arr(
                        pairs
                            .iter()
                            .map(|(id, p)| {
                                Json::Obj(vec![
                                    ("token".into(), Json::Str(piece(*id))),
                                    ("logprob".into(), Json::Num(*p as f64)),
                                ])
                            })
                            .collect(),
                    ),
                ));
            }
            Json::Obj(o)
        })
        .collect();
    Json::Obj(vec![("content".into(), Json::Arr(content))])
}

/// A turn that ended in calls reports `tool_calls` — unless it ran out of budget first, which is the
/// more specific truth.
fn finish_of(report: &GenReport, reply: &Reply) -> Finish {
    if reply.has_calls() && report.finish != Finish::Length {
        Finish::ToolCalls
    } else {
        report.finish
    }
}

fn chat_json(info: &Info, tok: &Tokenizer, r: &Req, report: &GenReport, reply: &Reply) -> Response {
    let fin = finish_of(report, reply);
    let choice = Json::Obj(vec![
        ("index".into(), Json::Num(0.0)),
        ("message".into(), message_of(reply)),
        (
            "logprobs".into(),
            if r.gen.want_logprobs { logprobs_of(tok, report) } else { Json::Null },
        ),
        ("finish_reason".into(), Json::Str(fin.as_str().into())),
    ]);
    Response::json(
        200,
        Json::Obj(vec![
            ("id".into(), Json::Str(r.id.clone())),
            ("object".into(), Json::Str("chat.completion".into())),
            ("created".into(), Json::Num(r.created as f64)),
            ("model".into(), Json::Str(r.alias.clone())),
            ("system_fingerprint".into(), Json::Str("fp_supernova".into())),
            ("choices".into(), Json::Arr(vec![choice])),
            ("usage".into(), usage(info, report)),
            ("timings".into(), timings(report)),
        ]),
    )
}

fn text_json(info: &Info, tok: &Tokenizer, r: &Req, report: &GenReport) -> Response {
    let mut choice: Vec<(String, Json)> = Vec::new();
    choice.push(("index".into(), Json::Num(0.0)));
    if r.native {
        // llama.cpp's `/completion` answers the same text under both names, and its clients read
        // `content`.
        choice.push(("content".into(), Json::Str(report.text.clone())));
    }
    choice.push(("text".into(), Json::Str(report.text.clone())));
    choice.push((
        "logprobs".into(),
        if r.gen.want_logprobs { logprobs_of(tok, report) } else { Json::Null },
    ));
    choice.push(("finish_reason".into(), Json::Str(finish_of(report, &Reply::default()).as_str().into())));
    let mut out: Vec<(String, Json)> = vec![
        ("id".into(), Json::Str(r.id.clone())),
        ("object".into(), Json::Str("text_completion".into())),
        ("created".into(), Json::Num(r.created as f64)),
        ("model".into(), Json::Str(r.alias.clone())),
        ("system_fingerprint".into(), Json::Str("fp_supernova".into())),
        ("choices".into(), Json::Arr(vec![Json::Obj(choice)])),
        ("usage".into(), usage(info, report)),
        ("timings".into(), timings(report)),
    ];
    if r.native && !report.top_logprobs.is_empty() {
        // pi's classifier reads `completion_probabilities[0].top_logprobs` — the whole reason the
        // native route exists. Its tokens are the vocabulary ids, which is what the reference's
        // `token` field carries when `post_sampling_probs` is false.
        let rows: Vec<Json> = report
            .top_logprobs
            .iter()
            .map(|pairs| {
                Json::Obj(vec![(
                    "top_logprobs".into(),
                    Json::Arr(
                        pairs
                            .iter()
                            .map(|(id, p)| {
                                Json::Obj(vec![
                                    ("token".into(), Json::Str(id.to_string())),
                                    ("bytes".into(), Json::Arr(Vec::new())),
                                    ("prob".into(), Json::Num(*p as f64)),
                                ])
                            })
                            .collect(),
                    ),
                )])
            })
            .collect();
        out.push((
            "completion_probabilities".into(),
            Json::Arr(vec![Json::Obj(vec![("completion_probabilities".into(), Json::Arr(rows))])]),
        ));
    }
    Response::json(200, Json::Obj(out))
}

// ---------------------------------------------------------------------------------------------
// streaming
// ---------------------------------------------------------------------------------------------

fn sse_head(info: &Info) -> String {
    let cors = if info.cors {
        "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: content-type, authorization, x-api-key\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    } else {
        ""
    };
    format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{cors}Transfer-Encoding: chunked\r\n\r\n")
}

/// The role chunk, sent before any content exists.
fn first_chunk(r: &Req) -> Json {
    chunk_body(r, Json::Obj(vec![("role".into(), Json::Str("assistant".into()))]), None)
}

fn chunk_body(r: &Req, delta: Json, finish: Option<&str>) -> Json {
    Json::Obj(vec![
        ("id".into(), Json::Str(r.id.clone())),
        ("object".into(), Json::Str("chat.completion.chunk".into())),
        ("created".into(), Json::Num(r.created as f64)),
        ("model".into(), Json::Str(r.alias.clone())),
        ("system_fingerprint".into(), Json::Str("fp_supernova".into())),
        (
            "choices".into(),
            Json::Arr(vec![Json::Obj(vec![
                ("index".into(), Json::Num(0.0)),
                ("delta".into(), delta),
                (
                    "finish_reason".into(),
                    match finish {
                        Some(f) => Json::Str(f.into()),
                        None => Json::Null,
                    },
                ),
            ])]),
        ),
    ])
}

/// The SSE half. Every chunk carries the same id/created/model; the delta fields carry only what is
/// new; the order is fixed — role, reasoning, content, call fragments, finish, usage, `[DONE]`. A chunk
/// that turns out to be a reject never re-sends text, because the splitter only ever emits what it has
/// not emitted (`ReplyStream` re-parses and diffs).
struct Sse {
    info: Info,
    r: Req,
    stream: ReplyStream,
    status: Status,
}

impl Sse {
    fn chunk(&self, delta: Json, finish: Option<&str>) -> Vec<u8> {
        chunked(format!("data: {}\n\n", chunk_body(&self.r, delta, finish).dump()).as_bytes())
    }

    /// The engine has decoded `text` so far: emit whichever part of it is now attributable.
    fn delta(&mut self, text: &str) -> Vec<u8> {
        let d = self.stream.push(text);
        self.emit(d)
    }

    /// The end of the stream: the held-back tail, the last bytes of any call, the finish chunk,
    /// maybe usage.
    fn tail(&mut self, report: &GenReport, _reply: &Reply) -> Vec<u8> {
        let d = self.stream.finish(&report.text);
        let mut out = self.emit(d);
        let fin = finish_of(report, _reply);
        out.extend_from_slice(&self.chunk(Json::Obj(Vec::new()), Some(fin.as_str())));
        if self.r.include_usage {
            let body = Json::Obj(vec![
                ("id".into(), Json::Str(self.r.id.clone())),
                ("object".into(), Json::Str("chat.completion.chunk".into())),
                ("created".into(), Json::Num(self.r.created as f64)),
                ("model".into(), Json::Str(self.r.alias.clone())),
                ("choices".into(), Json::Arr(Vec::new())),
                ("usage".into(), usage(&self.info, report)),
            ]);
            out.extend_from_slice(&chunked(format!("data: {}\n\n", body.dump()).as_bytes()));
        }
        out
    }

    /// Turn one attributed slice into chunks. A call is not one object that appears at the end: the
    /// chunk that names it goes out when the name exists, and every later one carries more of its
    /// arguments. A client concatenates those and parses the result.
    fn emit(&mut self, d: chat::ReplyDelta) -> Vec<u8> {
        let mut out = Vec::new();
        if !d.reasoning.is_empty() {
            self.status.phase(Phase::Thinking { chars: d.reasoning.len() });
            out.extend_from_slice(&self.chunk(Json::Obj(vec![("reasoning_content".into(), Json::Str(d.reasoning))]), None));
        }
        if !d.content.is_empty() {
            self.status.phase(Phase::Content { chars: d.content.len() });
            out.extend_from_slice(&self.chunk(Json::Obj(vec![("content".into(), Json::Str(d.content))]), None));
        }
        for c in d.calls {
            if !c.name.is_empty() {
                self.status.phase(Phase::Call { index: c.index, name: c.name.clone() });
            }
            out.extend_from_slice(&self.chunk(call_delta_json(&c), None));
        }
        out
    }
}

/// One tool-call delta in the shape the reference sends: the header chunk carries `id`, `type` and
/// `function.name`; the ones after it carry `function.arguments` and are keyed by `index` only.
fn call_delta_json(c: &chat::CallDelta) -> Json {
    let mut tc: Vec<(String, Json)> = vec![("index".into(), Json::Num(c.index as f64))];
    if !c.id.is_empty() {
        tc.push(("id".into(), Json::Str(c.id.clone())));
        tc.push(("type".into(), Json::Str("function".into())));
    }
    let mut f: Vec<(String, Json)> = Vec::new();
    if !c.name.is_empty() {
        f.push(("name".into(), Json::Str(c.name.clone())));
    }
    f.push(("arguments".into(), Json::Str(c.arguments.clone())));
    tc.push(("function".into(), Json::Obj(f)));
    Json::Obj(vec![("tool_calls".into(), Json::Arr(vec![Json::Obj(tc)]))])
}

/// The streamed half of `/v1/completions`. It has no framing to parse — the completion is the text —
/// so its only rule is the one `drive()` has too: never send a tail that could still turn out to be a
/// stop sequence, and cut at the first complete one.
struct TextStream<'a> {
    info: &'a Info,
    r: &'a Req,
    stop: sn_core::stop::Stop,
    sent: usize,
    status: Status,
}

impl TextStream<'_> {
    fn chunk(&self, text: &str, finish: Option<&str>) -> Vec<u8> {
        let choice = Json::Obj(vec![
            ("text".into(), Json::Str(text.into())),
            ("index".into(), Json::Num(0.0)),
            ("logprobs".into(), Json::Null),
            (
                "finish_reason".into(),
                match finish {
                    Some(f) => Json::Str(f.into()),
                    None => Json::Null,
                },
            ),
        ]);
        let body = Json::Obj(vec![
            ("id".into(), Json::Str(self.r.id.clone())),
            ("object".into(), Json::Str("text_completion".into())),
            ("created".into(), Json::Num(self.r.created as f64)),
            ("model".into(), Json::Str(self.r.alias.clone())),
            ("system_fingerprint".into(), Json::Str("fp_supernova".into())),
            ("choices".into(), Json::Arr(vec![choice])),
        ]);
        chunked(format!("data: {}\n\n", body.dump()).as_bytes())
    }

    fn delta(&mut self, text: &str) -> Vec<u8> {
        let bytes = text.as_bytes();
        let safe = match sn_core::stop::first_match(bytes, &self.stop.sequences) {
            Some((at, _)) => at,
            None => bytes.len() - sn_core::stop::held_back(bytes, &self.stop.sequences),
        };
        if safe <= self.sent {
            return Vec::new();
        }
        let piece = String::from_utf8_lossy(&bytes[self.sent..safe]).into_owned();
        self.sent = safe;
        self.status.phase(Phase::Content { chars: piece.len() });
        self.chunk(&piece, None)
    }

    fn tail(&mut self, report: &GenReport) -> Vec<u8> {
        let mut out = Vec::new();
        // Whatever the stop rules held back at the end of the stream is owed, unless the answer stopped
        // before it — which is what `report.text` (the truncated text) is the authority on.
        if report.text.len() > self.sent {
            let piece = String::from_utf8_lossy(&report.text.as_bytes()[self.sent..]).into_owned();
            self.sent = report.text.len();
            out.extend_from_slice(&self.chunk(&piece, None));
        }
        out.extend_from_slice(&self.chunk("", Some(finish_of(report, &Reply::default()).as_str())));
        if self.r.include_usage {
            let body = Json::Obj(vec![
                ("id".into(), Json::Str(self.r.id.clone())),
                ("object".into(), Json::Str("text_completion".into())),
                ("created".into(), Json::Num(self.r.created as f64)),
                ("model".into(), Json::Str(self.r.alias.clone())),
                ("choices".into(), Json::Arr(Vec::new())),
                ("usage".into(), usage(self.info, report)),
            ]);
            out.extend_from_slice(&chunked(format!("data: {}\n\n", body.dump()).as_bytes()));
        }
        out
    }
}

/// One `Transfer-Encoding: chunked` frame.
pub fn chunked(bytes: &[u8]) -> Vec<u8> {
    let mut out = format!("{:x}\r\n", bytes.len()).into_bytes();
    out.extend_from_slice(bytes);
    out.extend_from_slice(b"\r\n");
    out
}

/// The terminating zero-length frame of a chunked body.
pub fn chunked_end() -> Vec<u8> {
    b"0\r\n\r\n".to_vec()
}

// ---------------------------------------------------------------------------------------------
// /state
// ---------------------------------------------------------------------------------------------

fn state(info: &Info, req: &Request, gen: &mut dyn Engine, _keep_alive: bool) -> Response {
    let body = match req.json() {
        Ok(b) => b,
        Err(e) => return bad(format!("invalid JSON body: {e}")),
    };
    let path = match body.get("path").and_then(|v| v.as_str()) {
        Some(p) => p.to_string(),
        None => return bad("path is required"),
    };
    let session = body
        .get("session_id")
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_string();
    let loaded = req.path == "/state/load";
    let out = if loaded { gen.load_state(&session, &path) } else { gen.save_state(&session, &path) };
    match out {
        Ok(j) => {
            let mut entries = vec![
                ("session_id".into(), Json::Str(session)),
                ("model".into(), Json::Str(info.id.clone())),
            ];
            if let Json::Obj(extra) = j {
                entries.extend(extra);
            }
            Response::json(200, Json::Obj(entries))
        }
        Err(e) => e.response(),
    }
}
