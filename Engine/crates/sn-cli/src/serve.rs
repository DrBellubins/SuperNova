//! `sn serve` — one GGUF, one port, OpenAI-compatible (Phase 10.3 transport, 10.5 sessions).
//!
//! The socket handling lives here and the HTTP semantics live in `sn_serve`, whose `gen::dispatch`
//! writes every response — JSON or SSE — through the sink below. What this file adds is the part that
//! cannot be pure: the engine, the sessions, and the accept loop.
//!
//! Sessions are the interesting half. A slot is one captured `n_seq` program plus the cache that
//! belongs to it, and a session key pins a conversation to a slot so its next turn reuses the prefix
//! (design-plan §10.5). The reuse is honest: the engine reports how many prompt tokens it did not
//! prefill, and that number is what `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`
//! carry. Concurrency is `--parallel N`, and it is a *capacity*, not a thread pool: the accept loop is
//! sequential because one model and one set of graphs serialise requests anyway, so a second session
//! queues rather than interleaving, and the ceiling is checked when the engine opens (which allocates
//! every sequence's regions) — not when a request arrives.

use std::collections::HashMap;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::time::Instant;

use sn_core::bpe::Tokenizer;
use sn_core::gguf::Gguf;
use sn_core::json::Json;
use sn_core::plan::{Hyperparams, Plan};
use sn_core::stop::Stop;
use sn_core::vocab::Vocab;
use sn_core::{Error, Result};
use sn_hip::cache::KvKind;
use sn_hip::driver::{Engine, EngineCfg};
use sn_hip::generate::{Constraint, OnText};
use sn_serve::gen::{self, Finish, GenError, GenReport, GenRequest, Phase, Status};
use sn_serve::{parse, Info, Request};

const MAX_BODY: usize = 32 << 20;

/// The most per-token mask cost a constrained request may be asked for, in milliseconds. See the
/// probe in `Server::run`.
const GRAMMAR_MASK_BUDGET_MS: f64 = 250.0;

/// The streaming sink of [`sn_hip::generate::Engine::generate_cached_stream`], boxed so it can live
/// beside the request it feeds.
type Sink<'a> = Box<dyn FnMut(&[u8]) + 'a>;

/// What the current request is doing, written where the operator can see it.
///
/// Before this, `sn serve` printed one line per request *after* it finished. So a 2 000-token prompt
/// looked like a hung server for the second and a half it was prefilling, a tool call looked like a
/// hang for as long as the model wrote one, and the only way to ask "how fast is it going" was to read
/// the `timings` object out of the response body. The phases come from [`Phase`]: the engine reports
/// prefill and decode, `sn_serve::gen` reports reasoning and calls.
///
/// On a terminal the line is rewritten in place, at a bounded rate — the point is a moving indicator,
/// not a log. Everywhere else (a file, CI, `journalctl`) each phase change gets one prefixed line,
/// because that is what makes it greppable, and per-token lines would bury everything else.
struct Progress {
    /// Whether to redraw in place (`\r`) or write one line per change.
    live: bool,
    t0: Instant,
    prompt: usize,
    cached: usize,
    prefill_ms: f64,
    decode_ms: f64,
    decoded: usize,
    of: usize,
    tools: Vec<String>,
    think: usize,
    last_draw: Instant,
    /// Whether anything has been drawn for this request yet.
    drawn: bool,
}

const DRAW_EVERY_MS: u64 = 200;

impl Progress {
    fn new(live: bool) -> Progress {
        Progress {
            live,
            t0: Instant::now(),
            prompt: 0,
            cached: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decoded: 0,
            of: 0,
            tools: Vec::new(),
            think: 0,
            last_draw: Instant::now(),
            drawn: false,
        }
    }

    /// A request is starting: forget the last one.
    fn begin(&mut self) {
        self.t0 = Instant::now();
        self.prompt = 0;
        self.cached = 0;
        self.prefill_ms = 0.0;
        self.decode_ms = 0.0;
        self.decoded = 0;
        self.of = 0;
        self.tools.clear();
        self.think = 0;
        self.drawn = false;
    }

    fn on(&mut self, p: Phase) {
        match p {
            Phase::Prefill { tokens } => {
                self.prompt = tokens;
                // Only on a terminal, where it is the difference between "working" and "hung". A log
                // gets the settled line below, which is the one worth keeping.
                if self.live {
                    self.line(&format!("[prefill] {tokens} tokens"));
                }
            }
            Phase::Prefilled { tokens, cached, ms } => {
                self.prompt = tokens;
                self.cached = cached;
                self.prefill_ms = ms;
                let rate = if ms > 0.0 { 1000.0 * tokens.saturating_sub(cached) as f64 / ms } else { 0.0 };
                self.settle(&format!(
                    "[prefill] {tokens} tokens ({cached} cached) in {:.2} s = {rate:.1} tok/s",
                    ms / 1e3
                ));
            }
            Phase::Decoding { n, of } => {
                self.of = of;
                self.decoded = n;
                self.decode_ms = (Instant::now() - self.t0).as_secs_f64() * 1e3 - self.prefill_ms;
                if self.live && (n <= 1 || self.last_draw.elapsed().as_millis() as u64 >= DRAW_EVERY_MS) {
                    // Only redraw on a beat: 27 t/s is 27 reports a second, and a terminal that
                    // repaints every one of them spends its time on the indicator instead of the decode.
                    self.last_draw = Instant::now();
                    self.line(&self.decode_line());
                }
            }
            Phase::Thinking { chars } => self.think += chars,
            // The answer's character count adds nothing a token count does not already say.
            Phase::Content { .. } => {}
            Phase::Call { index: _, name } => {
                let name = if name.is_empty() { "(unnamed)".to_string() } else { name };
                if !self.tools.contains(&name) {
                    self.tools.push(name.clone());
                    // Worth its own line in either mode: a tool call is the moment an agent turn
                    // changes shape, and `grep '\[tool\]'` is how it is found afterwards.
                    self.settle(&format!("[tool] {name}"));
                }
            }
        }
    }

    /// The moving line: how far the decode has got, how fast, and what the turn has become.
    fn decode_line(&self) -> String {
        let rate = if self.decode_ms > 0.0 { 1000.0 * self.decoded as f64 / self.decode_ms } else { 0.0 };
        let mut s = format!(
            "[decode] {}/{} tok {:.2} s {rate:.1} tok/s",
            self.decoded, self.of, self.decode_ms / 1e3
        );
        if self.think > 0 {
            s.push_str(&format!(" · [think] {} ch", self.think));
        }
        for t in &self.tools {
            s.push_str(&format!(" · [tool] {t}"));
        }
        s
    }

    /// The line for a phase that has finished: it ends with a newline, so what stays in the log is the
    /// answer to "what did that cost".
    fn settle(&mut self, s: &str) {
        if self.live {
            eprint!("\r\x1b[2K{s}\n");
        } else {
            eprintln!("sn serve: {s}");
        }
        self.drawn = true;
    }

    /// A line that the next one of the same kind replaces.
    fn line(&mut self, s: &str) {
        if self.live {
            eprint!("\r\x1b[2K{s}");
            self.drawn = true;
        }
    }

    /// The request is over. The decode line is settled here rather than per token: in a log, one line
    /// that says how many tokens and how fast is worth more than a hundred that say it badly.
    fn end(&mut self) {
        if self.decoded > 0 {
            self.settle(&self.decode_line());
        } else if self.live && self.drawn {
            eprintln!();
        }
        self.drawn = false;
    }
}

/// What one sequence slot holds besides the cache: the ids it is known to contain, which is what a
/// prefix comparison runs against, and whether a request is standing on it.
#[derive(Clone, Default)]
struct Slot {
    transcript: Vec<u32>,
    busy: bool,
}

/// The engine plus the session bookkeeping around it. The tokenizer and vocabulary are borrowed, not
/// owned: the dispatcher needs the same tokenizer to turn a prompt into ids, and one table shared by
/// two owners is one table that cannot disagree with itself.
pub struct Server<'a> {
    eng: Engine,
    tok: &'a Tokenizer,
    vocab: &'a Vocab,
    chunk: usize,
    slots: Vec<Slot>,
    /// session key → slot index.
    keys: HashMap<String, usize>,
    /// What a state file must match to load here (see `sn_hip::driver::state_id`).
    state_id: sn_hip::driver::StateId,
}

impl Server<'_> {
    /// The slot a request runs on: its own session if it named one, otherwise the slot whose transcript
    /// already matches the most of this prompt (what `cache_prompt: true` means to llama.cpp), otherwise
    /// a free slot, otherwise the least-used one.
    fn pick(&mut self, req: &GenRequest) -> (usize, bool) {
        if let Some(k) = &req.session {
            if let Some(&s) = self.keys.get(k) {
                return (s, true);
            }
        }
        // A prefix match is only worth having if it is long; one shared `<|im_start|>` is noise.
        let mut best = (0usize, usize::MAX);
        for (i, s) in self.slots.iter().enumerate() {
            if s.busy {
                continue;
            }
            let common = req
                .ids
                .iter()
                .zip(s.transcript.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let free = s.transcript.len().saturating_sub(common);
            if common >= 8 && free < best.1 {
                best = (i, free);
            }
        }
        if best.1 != usize::MAX {
            return (best.0, false);
        }
        for (i, s) in self.slots.iter().enumerate() {
            if !s.busy && s.transcript.is_empty() {
                return (i, false);
            }
        }
        let i = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.transcript.len())
            .map(|(i, _)| i)
            .unwrap_or(0);
        (i, false)
    }

    /// The prompt's safe UTF-8 prefix: a completion is streamed as it is decoded, and half a
    /// multi-byte character must not reach a client as U+FFFD.
    fn safe_str(bytes: &[u8]) -> String {
        let mut end = bytes.len();
        while end > 0 {
            match std::str::from_utf8(&bytes[..end]) {
                Ok(s) => return s.to_string(),
                Err(e) if e.error_len().is_none() => end -= 1,
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(bytes).into_owned()
    }
}

impl gen::Engine for Server<'_> {
    fn run(
        &mut self,
        req: &GenRequest,
        feed: &mut gen::Feed,
    ) -> std::result::Result<GenReport, GenError> {
        let mut on_text = feed.text.take();
        let status = feed.status.clone();
        let (seq, named) = self.pick(req);
        self.slots[seq].busy = true;
        let outcome = (|| -> std::result::Result<GenReport, GenError> {
            // The sampled program exists the first time a request asks for anything but argmax — and
            // a grammar needs it even at temperature 0, because an argmax never consults a mask.
            let sampled = !sn_core::sampler::is_greedy(&req.params)
                || req.params.n_probs > 0
                || req.grammar.is_some();
            if sampled {
                self.eng.enable_sampler().map_err(|e| GenError::new(500, "server_error", e.to_string()))?;
            }
            let t0 = Instant::now();
            status.phase(Phase::Prefill { tokens: req.ids.len() });
            let cached = match req.conversation_len {
                Some(b) => self.eng.reuse_prefix_conversation(
                    seq,
                    &req.ids,
                    &self.slots[seq].transcript,
                    self.chunk,
                    b,
                ),
                None => self
                    .eng
                    .reuse_prefix(seq, &req.ids, &self.slots[seq].transcript, self.chunk),
            }
            .map_err(|e| GenError::new(500, "server_error", format!("could not prepare the cache: {e}")))?;
            // The shallow boundary, recorded before the first token is spent: the end of the prompt.
            // The deep one (after the loop, below) is only reusable when the template re-renders this
            // turn's reply to exactly the ids the model produced, which re-tokenization does not
            // reliably do — without this boundary a second turn would then re-prefill everything.
            // Failing to take it is not worth failing the request over, so it is only reported.
            if req.conversation_len.is_none() {
                if let Some(shallow) = self.eng.session_slot_shallow() {
                    if let Err(e) = self.eng.take_session_snapshot_at(seq, shallow) {
                        eprintln!("sn serve: session {seq}: no prompt boundary for the next turn: {e}");
                    }
                }
            }
            let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
            status.phase(Phase::Prefilled { tokens: req.ids.len(), cached, ms: prompt_ms });
            let stop = Stop::new(req.eos.clone(), &req.stop);
            let t1 = Instant::now();
            // A grammar is parsed once per request; the Constraint borrows it, so both live here.
            // A grammar is host work per token: one mask per step across 248 320 candidates. Most are
            // cheap (the digits grammar measures ~8 ms/token against ~114 ms/token of decode), but a
            // grammar whose derivatives *grow* costs more every step — and since this server's accept
            // loop is sequential, one such request is the whole server, with everyone else queued
            // behind a request that will not finish. So a floor on the cost is measured before the
            // request is allowed to run. It is only a floor: `Constraint` is advanced by the engine's
            // per-step decode, so nothing here can walk a grammar's derivatives without generated
            // tokens, and a grammar that starts cheap and grows past the budget gets through
            // (Docs/serving.md's known gaps — the schema path's repeated-pair defect is that shape).
            let parsed = match req.grammar.as_deref() {
                Some(g) => {
                    let grammar = sn_core::grammar::Grammar::parse(g)
                        .map_err(|e| GenError::new(400, "invalid_request_error", format!("grammar: {e}")))?;
                    // Only the *first* mask is measurable here: `Constraint` is advanced by the
                    // engine's per-step decode, so walking a grammar's derivatives needs generated
                    // tokens. A grammar that starts expensive is refused; one that starts cheap and
                    // grows is not caught by this probe (see Docs/serving.md's known gaps — the
                    // schema path's repeated-pair defect is exactly that shape).
                    let t = Instant::now();
                    Constraint::new(&grammar).mask(self.vocab);
                    let worst = t.elapsed().as_secs_f64() * 1e3;
                    if worst > GRAMMAR_MASK_BUDGET_MS {
                        return Err(GenError::new(
                            501,
                            "not_supported_error",
                            format!(
                                "this grammar would cost up to {worst:.0} ms of host mask work per token (budget {GRAMMAR_MASK_BUDGET_MS:.0} ms): its derivatives grow, so constraining it is slower than the decode it is trying to steer"
                            ),
                        ));
                    }
                    Some(grammar)
                }
                None => None,
            };
            let mut sink: Option<Sink<'_>> = on_text.take().map(|cb| {
                Box::new(move |b: &[u8]| cb(&Server::safe_str(b))) as Box<dyn FnMut(&[u8])>
            });
            // The engine calls this once per decoded token, with the ids of the whole span: which is
            // exactly the count the terminal indicator needs, taken from the source that cannot be
            // wrong about it.
            let decode_status = status.clone();
            let max_tokens = req.max_tokens;
            let tok = self.tok;
            let mut decode = move |gen: &[u32]| -> Vec<u8> {
                decode_status.phase(Phase::Decoding { n: gen.len(), of: max_tokens });
                tok.decode(gen)
            };
            // Both arms differ only in whether a grammar sits in front of the sampler; the sink is the
            // same, and casting the boxed closure once here is what keeps the call sites readable.
            let mut sink_ref = sink.as_deref_mut();
            let on: OnText<'_> = match sink_ref.as_mut() {
                Some(b) => Some(&mut **b),
                None => None,
            };
            let out = match &parsed {
                Some(g) => {
                    let mut c = Constraint::new(g);
                    self.eng
                        .generate_cached_stream(
                            seq,
                            &req.ids,
                            &req.params,
                            &stop,
                            req.max_tokens,
                            Some(&mut c),
                            Some(self.vocab),
                            on,
                            &mut decode,
                        )
                        .map_err(|e| GenError::new(500, "server_error", e.to_string()))?
                }
                None => self
                    .eng
                    .generate_cached_stream(
                        seq,
                        &req.ids,
                        &req.params,
                        &stop,
                        req.max_tokens,
                        None,
                        None,
                        on,
                        &mut decode,
                    )
                    .map_err(|e| GenError::new(500, "server_error", e.to_string()))?,
            };
            let predicted_ms = t1.elapsed().as_secs_f64() * 1e3;
            let finish = match out.reason {
                sn_hip::generate::Reason::Eos | sn_hip::generate::Reason::StopSequence => Finish::Stop,
                sn_hip::generate::Reason::MaxTokens | sn_hip::generate::Reason::NoToken => Finish::Length,
            };
            // The transcript is the whole turn, EOS included: it is what the next turn's prefix is
            // compared against, and the cache holds exactly these ids.
            self.slots[seq].transcript = out.ids.clone();
            if named {
                if let Some(k) = &req.session {
                    self.keys.insert(k.clone(), seq);
                }
            }
            let snapshot = self
                .eng
                .take_session_snapshot(seq)
                .map_err(|e| GenError::new(500, "server_error", format!("snapshot: {e}")))?;
            if snapshot == 0 {
                return Err(GenError::new(503, "unavailable_error", "the engine has no snapshot slot for sessions (open it with --snap >= n_draft + 1, and + 2 to keep a prompt boundary as well)"));
            }
            Ok(GenReport {
                text: String::from_utf8_lossy(&out.text).into_owned(),
                // `out.ids` is the whole turn — prompt first — so the generated part is what follows
                // the prompt, and that is the order `logprobs` entries are in.
                token_ids: out.ids[req.ids.len().min(out.ids.len())..].to_vec(),
                prompt_tokens: req.ids.len(),
                cached_tokens: cached,
                logprobs: out.logprobs,
                top_logprobs: out.top_logprobs,
                prompt_ms,
                predicted_ms,
                finish,
            })
        })();
        self.slots[seq].busy = false;
        outcome
    }

    fn save_state(&mut self, session: &str, path: &str) -> std::result::Result<Json, GenError> {
        let seq = self
            .keys
            .get(session)
            .copied()
            .or_else(|| self.slots.iter().position(|s| !s.transcript.is_empty()))
            .ok_or_else(|| GenError::new(404, "not_found_error", format!("no session {session:?} has a cache")))?;
        let ids = self.slots[seq].transcript.clone();
        let bytes = self
            .eng
            .save_state(seq, path, &self.state_id, &ids)
            .map_err(|e| GenError::new(500, "server_error", e.to_string()))?;
        Ok(Json::object::<Vec<(String, Json)>, String, Json>(vec![
            ("object".into(), Json::Str("state.saved".into())),
            ("path".into(), Json::Str(path.into())),
            ("tokens".into(), Json::Num(ids.len() as f64)),
            ("bytes".into(), Json::Num(bytes as f64)),
        ]))
    }

    fn load_state(&mut self, session: &str, path: &str) -> std::result::Result<Json, GenError> {
        let seq = self.keys.get(session).copied().unwrap_or(0);
        let info = self
            .eng
            .load_state(seq, path, &self.state_id)
            .map_err(|e| GenError::new(400, "invalid_request_error", e.to_string()))?;
        // A loaded cache is only reusable if the session knows which ids it holds — and the file says
        // so, which is why the ids are part of it.
        self.slots[seq].transcript = info.ids;
        self.keys.insert(session.to_string(), seq);
        Ok(Json::object::<Vec<(String, Json)>, String, Json>(vec![
            ("object".into(), Json::Str("state.loaded".into())),
            ("path".into(), Json::Str(path.into())),
            ("tokens".into(), Json::Num(info.len as f64)),
            ("bytes".into(), Json::Num(info.bytes as f64)),
        ]))
    }
}

fn request_on(stream: &mut std::net::TcpStream) -> Result<Option<Request>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        if let Some(parsed) = parse(&buf) {
            return parsed
                .map(Some)
                .map_err(|e| Error::msg(format!("bad request: {e}")));
        }
        match stream.read(&mut chunk) {
            Ok(0) => return Ok(None), // the peer closed before finishing
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() > MAX_BODY {
                    return Err(Error::msg("request larger than 32 MiB"));
                }
            }
            Err(e) => return Err(Error::msg(format!("read: {e}"))),
        }
    }
}

pub fn cmd_serve(positional: &[String], opt_val: impl Fn(&str) -> Option<String>) -> Result<String> {
    let chosen = crate::model::choose(&opt_val, positional.get(1).cloned(), "sn serve <model.gguf> [--host H] [--port P] [--ctx N] [--parallel N]")?;
    let path = chosen.path;
    // A value in `nova.json` says what a flag would otherwise default to, so it is spliced into the
    // same chain the flag value goes through: one parser, one error message, whether the number came
    // from the terminal or from the file — and a flag still wins.
    let cfg = crate::config::get();
    let sv = |key: &str| cfg.text(&["serve", key]);
    let host = opt_val("--host").or_else(|| sv("host")).unwrap_or_else(|| "127.0.0.1".into());
    let port: u16 = opt_val("--port")
        .or_else(|| sv("port"))
        .unwrap_or_else(|| "8080".into())
        .parse()
        .map_err(|_| Error::msg("--port is not a number"))?;
    let ctx: usize = opt_val("--ctx").or_else(|| sv("ctx")).and_then(|v| v.parse().ok()).unwrap_or(4096);
    let parallel: usize = opt_val("--parallel").or_else(|| sv("parallel")).and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let chunk: usize = opt_val("--chunk").or_else(|| sv("chunk")).and_then(|v| v.parse().ok()).unwrap_or(512);
    let kv = match opt_val("--kv").or_else(|| sv("kv")) {
        Some(v) => KvKind::parse(&v)?,
        None => KvKind::F16,
    };
    let alias = opt_val("--alias").or_else(|| sv("alias")).unwrap_or_else(|| path.rsplit('/').next().unwrap_or(&path).to_string());
    let api_keys: Vec<String> = match opt_val("--api-key").or_else(|| sv("api_keys")) {
        Some(v) => v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
        None => Vec::new(),
    };
    let cors = opt_val("--cors")
        .or_else(|| sv("cors"))
        .map(|v| v != "0" && v != "false")
        .unwrap_or(false);

    let g = Gguf::open(&path).map_err(|e| Error::msg(format!("{path}: {e}")))?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let tok = Tokenizer::load(&g)?;
    let vocab = Vocab::load(&g)?;
    let n_vocab = g.arr_len("tokenizer.ggml.tokens").unwrap_or(0) as u32;
    let info = Info {
        id: alias.clone(),
        n_vocab,
        n_ctx: ctx as u32,
        n_train_ctx: g.opt_u32("tokenizer.ggml.n_ctx_train").unwrap_or(ctx as u32),
        add_bos: g.opt_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        eos_ids: g.opt_u32("tokenizer.ggml.eos_token_id").map(|e| vec![e]).unwrap_or_default(),
        generated: format!("super nova, gguf {}", g.opt_str("general.name").unwrap_or("unknown")),
        api_keys,
        cors,
        parallel,
        // What a request that names no sampling fields runs with. Without a config file this is
        // `Params::default()`, i.e. greedy, which is what the server has always done.
        defaults: sn_core::config::sampling_defaults(&cfg),
    };

    // Sessions own one sequence each, and the snapshot slots that make prefix reuse legal are the last
    // ones — the deep boundary (end of the last turn) and the shallow one (end of the last prompt), so
    // that `--parallel N` and `--snap` are checked here, at startup, rather than at request time.
    let n_snap = opt_val("--snap")
        .or_else(|| sv("snap"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(2usize)
        .max(1);
    let cfg = EngineCfg {
        n_ctx: ctx,
        n_seq: parallel,
        n_snap,
        kv,
        fusion: sn_hip::driver::launchable_fusion(),
        drop_classes: Vec::new(),
        drop_match: None,
        n_chunk: chunk.max(1),
        n_draft: opt_val("--draft").or_else(|| sv("draft")).and_then(|v| v.parse().ok()).unwrap_or(0),
    };
    let t0 = Instant::now();
    let eng = Engine::open(&g, &plan, &cfg)?;
    let open_secs = t0.elapsed().as_secs_f64();
    eprint!("{}", eng.cache_report());
    let model_hash = sn_hip::driver::state_id(
        path.as_str(),
        g.file_len(),
        g.tensors().len(),
        g.opt_str("general.architecture").unwrap_or("?"),
        n_vocab as u64,
        info.n_train_ctx as u64,
    );
    let state_id = sn_hip::driver::StateId {
        model: model_hash,
        n_ctx: ctx as u64,
        kv: kv.name().to_string(),
    };
    let server = Server {
        eng,
        tok: &tok,
        vocab: &vocab,
        chunk: chunk.max(1),
        slots: vec![Slot::default(); parallel],
        keys: HashMap::new(),
        state_id,
    };
    let mut server = server;

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| Error::msg(format!("bind {addr}: {e}")))?;
    eprintln!(
        "sn serve: {alias} ({n_vocab} tokens, ctx {ctx}, {parallel} session(s)) on http://{addr} — open in {open_secs:.1} s, Ctrl-C to stop"
    );
    // One progress line for the whole server: the accept loop is sequential, so at most one request is
    // ever in flight, and the indicator can be a single reused line rather than a log.
    use std::io::IsTerminal as _;
    let prog = std::rc::Rc::new(std::cell::RefCell::new(Progress::new(std::io::stderr().is_terminal())));
    let status = {
        let prog = prog.clone();
        Status::new(move |p| prog.borrow_mut().on(p))
    };
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("sn serve: accept: {e}");
                continue;
            }
        };
        let started = Instant::now();
        prog.borrow_mut().begin();
        match request_on(&mut stream) {
            Ok(Some(req)) => {
                let method = req.method.clone();
                let p = req.path.clone();
                let body_len = req.body.len();
                prog.borrow_mut().begin();
                let write = &mut |bytes: &[u8]| stream.write_all(bytes);
                let keep = match sn_serve::gen::dispatch(&info, &tok, &req, &mut server, &status, write) {
                    Ok(k) => k,
                    Err(e) => {
                        eprintln!("sn serve: write: {e}");
                        false
                    }
                };
                prog.borrow_mut().end();
                eprintln!(
                    "sn serve: {method} {p} body={body_len} in {:.1} ms{}",
                    started.elapsed().as_secs_f64() * 1e3,
                    if keep { "" } else { " (closing)" }
                );
                if !keep {
                    let _ = stream.shutdown(std::net::Shutdown::Write);
                }
            }
            Ok(None) => { prog.borrow_mut().end(); }
            Err(e) => {
                prog.borrow_mut().end();
                let r = sn_serve::Response::error(400, "invalid_request_error", e.to_string());
                let _ = stream.write_all(r.header().as_bytes());
                let _ = stream.write_all(&r.body);
            }
        }
    }
    Ok(String::new())
}
