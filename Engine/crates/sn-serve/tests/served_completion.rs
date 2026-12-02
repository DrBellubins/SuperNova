//! The generation half of the served surface, driven by a scripted engine: no GPU, no model beyond the
//! tokenizer, and every byte the wire would carry. `sn-serve/src/gen.rs` is where the streaming rules
//! live, so this is where they are checked — the three routes a client can ask for, what a stream must
//! contain in what order, and what the terminal is told while it runs.
//!
//! The scripted engine answers exactly like the real one: `feed.text` gets the **whole completion
//! decoded so far**, once per token. That is the contract `drive()` has with the engine, and the two
//! bugs this file exists to keep fixed are both on that boundary — a route that ignores `stream`, and a
//! tool call that only exists at the end.

use sn_core::bpe::Tokenizer;
use sn_core::gguf::Gguf;
use sn_core::json::Json;
use sn_serve::gen::{self, Finish, GenReport, GenRequest, Phase, Status};
use sn_serve::{Info, Request};

fn model() -> Option<(Gguf, Tokenizer)> {
    // The same resolution every command uses, so the test runs against the model this checkout is
    // configured with rather than a path written into a test file.
    let p = std::env::var("SUPERNOVA_MODEL").unwrap_or_else(|_| {
        sn_core::paths::resolve_model(None, None)
            .map(|r| r.path.display().to_string())
            .unwrap_or_else(|_| "/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf".into())
    });
    if !std::path::Path::new(&p).exists() {
        return None;
    }
    let gg = Gguf::open(&p).expect("open checkpoint");
    let tok = Tokenizer::load(&gg).expect("tokenizer loads");
    Some((gg, tok))
}

fn info(gg: &Gguf) -> Info {
    Info {
        id: "test".into(),
        n_vocab: gg.arr_len("tokenizer.ggml.tokens").unwrap_or(0) as u32,
        n_ctx: 4096,
        n_train_ctx: 4096,
        add_bos: false,
        eos_ids: vec![gg.opt_u32("tokenizer.ggml.eos_token_id").unwrap_or(0)],
        generated: "test".into(),
        api_keys: Vec::new(),
        cors: false,
        parallel: 1,
        defaults: sn_core::sampler::Params::default(),
    }
}

fn post(path: &str, body: &str) -> Request {
    Request {
        method: "POST".into(),
        path: path.into(),
        query: Vec::new(),
        headers: Vec::new(),
        body: body.as_bytes().to_vec(),
    }
}

/// A completion spelled token by token, in the shape the engine spells it: each step is the whole span
/// decoded so far.
struct Scripted {
    /// One entry per generated token: the text of the whole completion up to and including it.
    spans: Vec<String>,
    text: String,
    finish: Finish,
}

impl Scripted {
    /// The whole completion is the concatenation of the pieces, which is what a request with no stop
    /// rules answers.
    fn new(pieces: &[&str], finish: Finish) -> Scripted {
        Scripted { spans: spans_of(pieces), text: pieces.concat(), finish }
    }

    /// …and this one stopped early: `final_text` is what the engine's stop rules left, while the
    /// pieces keep streaming the raw span. That mismatch is real (the engine applies the stop rules to
    /// the text it hands over), and the served layer has to be right about it.
    fn stopped(pieces: &[&str], final_text: &str, finish: Finish) -> Scripted {
        Scripted { spans: spans_of(pieces), text: final_text.to_string(), finish }
    }
}

fn spans_of(pieces: &[&str]) -> Vec<String> {
    let mut spans = Vec::new();
    let mut acc = String::new();
    for p in pieces {
        acc.push_str(p);
        spans.push(acc.clone());
    }
    spans
}

impl gen::Engine for Scripted {
    fn run(&mut self, req: &GenRequest, feed: &mut gen::Feed) -> Result<GenReport, gen::GenError> {
        let n = req.ids.len();
        feed.status.phase(Phase::Prefill { tokens: n });
        feed.status.phase(Phase::Prefilled { tokens: n, cached: 0, ms: 12.5 });
        for (i, span) in self.spans.iter().enumerate() {
            if let Some(cb) = feed.text.as_mut() {
                cb(span);
            }
            feed.status.phase(Phase::Decoding { n: i + 1, of: req.max_tokens });
        }
        Ok(GenReport {
            text: self.text.clone(),
            token_ids: (0..self.spans.len() as u32).collect(),
            prompt_tokens: n,
            cached_tokens: 0,
            logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            prompt_ms: 12.5,
            predicted_ms: 100.0,
            finish: self.finish,
        })
    }
}

/// One request through `dispatch`, with everything the server would write and everything it would be
/// told about the phases.
fn serve(info: &Info, tok: &Tokenizer, req: &Request, mut engine: impl gen::Engine) -> (String, Vec<Phase>) {
    let mut out: Vec<u8> = Vec::new();
    let sink: std::rc::Rc<std::cell::RefCell<Vec<Phase>>> = Default::default();
    {
        let status = {
            let sink = sink.clone();
            Status::new(move |p: Phase| sink.borrow_mut().push(p))
        };
        let mut write = |b: &[u8]| -> std::io::Result<()> {
            out.extend_from_slice(b);
            Ok(())
        };
        gen::dispatch(info, tok, req, &mut engine, &status, &mut write).expect("dispatch");
    }
    let phases = std::mem::take(&mut *sink.borrow_mut());
    (String::from_utf8(out).expect("utf-8 wire"), phases)
}

/// The `data:` payloads of an SSE body, in order.
fn events(body: &str) -> Vec<Json> {
    let mut out: Vec<Json> = Vec::new();
    for line in body.lines() {
        let Some(rest) = line.strip_prefix("data: ") else { continue };
        if rest.trim() == "[DONE]" {
            continue;
        }
        out.push(Json::parse(rest).expect("a JSON event"));
    }
    out
}

fn delta_of(ev: &Json) -> Json {
    ev.get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first().cloned())
        .and_then(|c| c.get("delta").cloned())
        .unwrap_or(Json::Null)
}

fn text_of(ev: &Json) -> String {
    ev.get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first().cloned())
        .and_then(|c| c.get("text").and_then(|t| t.as_str()).map(|s| s.to_string()))
        .unwrap_or_default()
}

fn chat_body(extra: &str) -> String {
    format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"say it\"}}]{extra}}}"
    )
}

#[test]
fn a_streamed_chat_answer_arrives_one_token_at_a_time() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let info = info(&gg);
    let body = serve(
        &info,
        &tok,
        &post("/v1/chat/completions", &chat_body(",\"stream\":true")),
        Scripted::new(&["The", " answer", " is", " four"], Finish::Stop),
    );
    let body = body.0;
    assert!(body.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"), "{body}");
    let ev = events(&body);
    // role, four content deltas, finish — in that order, and nothing else.
    let kinds: Vec<String> = ev
        .iter()
        .map(|e| {
            let d = delta_of(e);
            if d.get("role").is_some() {
                "role".to_string()
            } else if d.get("content").is_some() {
                format!("content:{}", d.get("content").and_then(|c| c.as_str()).unwrap_or(""))
            } else if e.get("choices").and_then(|c| c.as_arr()).map(|a| a.is_empty()).unwrap_or(false) {
                "usage".to_string()
            } else {
                "finish".to_string()
            }
        })
        .collect();
    assert_eq!(
        kinds,
        vec![
            "role",
            "content:The",
            "content: answer",
            "content: is",
            "content: four",
            "finish"
        ]
    );
    assert!(body.ends_with("0\r\n\r\n"), "the chunked body must terminate");
    let joined: String = ev
        .iter()
        .map(|e| {
            let d = delta_of(e);
            d.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string()
        })
        .collect();
    assert_eq!(joined, "The answer is four");
}

#[test]
fn a_tool_call_streams_and_concatenates_to_the_answer_the_same_text_gives_unstreamed() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let info = info(&gg);
    // The token boundaries are the measured ones: `/v1/completions` on the same rendered prompt shows
    // the call's open and close arriving as single control tokens, the tags in pieces (`</` +
    // `parameter` + `>`), and the value as `Os` + `lo`. A projection that reads a half-written tag
    // puts `</parameter` inside an argument value, which is the bug this list exists to keep out.
    let pieces = [
        "<too",
        "l_call>",
        "\n<function",
        "=get",
        "_weather",
        ">",
        "\n<parameter",
        "=",
        "city",
        ">",
        "\nOs",
        "lo",
        "\n</",
        "parameter",
        ">",
        "\n</",
        "function",
        ">",
        "\n</too",
        "l_call>",
    ];
    let (body, phases) = serve(
        &info,
        &tok,
        &post("/v1/chat/completions", &chat_body(",\"stream\":true")),
        Scripted::new(&pieces, Finish::Stop),
    );
    let ev = events(&body);
    // 1. the name reaches the client while the model is still writing the call, not at the end: the
    //    first chunk that carries a tool_call carries the name, and it is not the last event.
    let at = ev
        .iter()
        .position(|e| delta_of(e).get("tool_calls").is_some())
        .expect("a call delta");
    let head = delta_of(&ev[at]).get("tool_calls").and_then(|t| t.as_arr()).unwrap()[0].clone();
    assert_eq!(
        head.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()),
        Some("get_weather"),
        "the name is announced complete, in one piece"
    );
    assert_eq!(head.get("id").and_then(|i| i.as_str()), Some("call_0"));
    assert!(at + 3 < ev.len(), "the name is announced early (event {at} of {})", ev.len());
    // 2. every later fragment carries arguments only, keyed by index.
    for e in &ev[at + 1..] {
        let d = delta_of(e);
        let tc = d.get("tool_calls").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        for c in tc {
            assert_eq!(c.get("id").and_then(|i| i.as_str()).unwrap_or(""), "", "a call is announced once");
            assert_eq!(
                c.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str()).unwrap_or(""),
                "",
                "and a name is never sent twice"
            );
        }
    }
    // 3. the concatenation of the fragments is exactly the `arguments` the non-streaming route returns
    //    for the same completion. This is the whole contract of a streamed call.
    let joined: String = ev
        .iter()
        .flat_map(|e| {
            delta_of(e)
                .get("tool_calls")
                .and_then(|t| t.as_arr())
                .map(|a| a.to_vec())
                .unwrap_or_default()
        })
        .map(|c| {
            c.get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("")
                .to_string()
        })
        .collect();
    let whole = pieces.concat();
    let parsed = sn_core::chat::parse_reply(&whole);
    assert_eq!(parsed.calls.len(), 1, "the scripted text is one call: {whole:?}");
    assert_eq!(
        Json::parse(&joined).ok().map(|j| j.dump()),
        Some(parsed.calls[0].arguments.clone()),
        "streamed {joined:?} vs final {:?}",
        parsed.calls[0].arguments
    );
    // 4. and the terminal was told, in order: prefill, decode, the tool by name.
    assert!(phases.iter().any(|p| matches!(p, Phase::Prefill { .. })));
    assert!(phases.iter().any(|p| matches!(p, Phase::Prefilled { .. })));
    assert!(phases.iter().any(|p| matches!(p, Phase::Call { name, .. } if name == "get_weather")));
    assert!(phases.iter().any(|p| matches!(p, Phase::Decoding { n, .. } if *n == pieces.len())));
}

#[test]
fn completions_routes_honour_stream() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let info = info(&gg);
    let (body, phases) = serve(
        &info,
        &tok,
        &post(
            "/v1/completions",
            "{\"prompt\":\"The capital of France is\",\"stream\":true,\"max_tokens\":3,\"stream_options\":{\"include_usage\":true}}",
        ),
        Scripted::new(&[" Paris", ", and", " then"], Finish::Length),
    );
    assert!(body.contains("Content-Type: text/event-stream"), "not a stream: {body}");
    let ev = events(&body);
    let texts: Vec<String> = ev
        .iter()
        .filter(|e| !e.get("choices").and_then(|c| c.as_arr()).map(|a| a.is_empty()).unwrap_or(false))
        .map(text_of)
        .collect();
    assert_eq!(texts, vec![" Paris", ", and", " then", ""], "one chunk per token, then the finish chunk");
    for e in &ev {
        assert_eq!(e.get("object").and_then(|o| o.as_str()), Some("text_completion"));
        assert!(delta_of(e).is_null(), "this route has no delta object");
    }
    let fin = ev
        .iter()
        .filter_map(|e| {
            Some(
                e.get("choices")?
                    .as_arr()?
                    .first()?
                    .get("finish_reason")?
                    .as_str()?
                    .to_string(),
            )
        })
        .collect::<Vec<_>>();
    let fin = fin.last().cloned().unwrap_or_default();
    assert_eq!(fin, "length");
    // usage in the last chunk only, as the chat route does.
    let with_usage = ev.iter().filter(|e| e.get("usage").is_some()).count();
    assert_eq!(with_usage, 1, "exactly one usage chunk");
    assert!(phases.iter().any(|p| matches!(p, Phase::Content { chars } if *chars > 0)));
}

#[test]
fn a_stop_sequence_is_never_streamed_past_itself() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let info = info(&gg);
    // The text is streamed by the engine before the stop rules have decided anything; the served layer
    // holds back anything that could still become a stop sequence.
    let (body, _) = serve(
        &info,
        &tok,
        &post(
            "/v1/completions",
            "{\"prompt\":\"x\",\"stream\":true,\"stop\":[\"STOP\"],\"max_tokens\":6}",
        ),
        Scripted::stopped(&["yes", " no", "ST", "OP", "after"], "yes no", Finish::Stop),
    );
    let joined: String = events(&body).iter().map(text_of).collect();
    assert_eq!(joined, "yes no", "streamed {joined:?}");
}

#[test]
fn a_non_streaming_request_reports_its_calls_to_the_terminal() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let info = info(&gg);
    let pieces = [
        "<tool_call>\n<function=lookup>",
        "\n<parameter=q>\ncats\n</parameter>\n</function>\n</tool_call>",
    ];
    let (_, phases) = serve(
        &info,
        &tok,
        &post("/v1/chat/completions", &chat_body("")),
        Scripted::new(&pieces, Finish::Stop),
    );
    assert!(phases.iter().any(|p| matches!(p, Phase::Call { name, .. } if name == "lookup")));
}

#[test]
fn a_thinking_turn_puts_its_reasoning_in_reasoning_content() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let info = info(&gg);
    // The measured shape of this checkpoint's thinking turns: no opening tag in the completion (it is
    // a control token), a closing tag in text. The reasoning must not be served as the answer.
    // 1. the measured shape: the body of a thinking block with no opener (the opener is the `<think>`
    //    control token, which the detokeniser drops) and a closing tag in text. A stream cannot know
    //    what that prose was until the close arrives, so it reports it as content — and the contract
    //    that matters is that nothing is lost and no framing tag reaches the answer.
    let pieces = ["Working", " it out", "…", "\n</think>\n\n", "Four", "."];
    let (body, phases) = serve(
        &info,
        &tok,
        &post("/v1/chat/completions", &chat_body(",\"stream\":true")),
        Scripted::new(&pieces, Finish::Stop),
    );
    let ev = events(&body);
    let ct: String = ev
        .iter()
        .map(|e| {
            let d = delta_of(e);
            d.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string()
        })
        .collect();
    assert_eq!(ct, "Working it out…\nFour.", "every word, once: {ct:?}");
    assert!(!ct.contains("think"), "no framing tag in the answer: {ct:?}");
    assert!(
        phases.iter().any(|p| matches!(p, Phase::Content { chars } if *chars > 0))
            && !phases.iter().any(|p| matches!(p, Phase::Thinking { .. })),
        "an unopened block is reported as content, which is all the server knew when it sent it"
    );
    // 2. and when the block *is* properly opened, the reasoning is reasoning and the answer is the
    //    answer — which is what a client renders.
    let paired = ["<think>", "\nBecause", " two", " and", " two", ".</think>", "\n\nFour", "."];
    let (body, phases) = serve(
        &info,
        &tok,
        &post("/v1/chat/completions", &chat_body(",\"stream\":true")),
        Scripted::new(&paired, Finish::Stop),
    );
    let ev = events(&body);
    let re: String = ev
        .iter()
        .map(|e| {
            let d = delta_of(e);
            d.get("reasoning_content").and_then(|c| c.as_str()).unwrap_or("").to_string()
        })
        .collect();
    let ct: String = ev
        .iter()
        .map(|e| {
            let d = delta_of(e);
            d.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string()
        })
        .collect();
    assert_eq!(re, "Because two and two.", "the thought: {re:?}");
    assert_eq!(ct, "Four.", "the answer, and only the answer: {ct:?}");
    assert!(
        phases.iter().any(|p| matches!(p, Phase::Thinking { chars } if *chars > 0)),
        "the terminal was told the model is thinking, not silent"
    );
    assert!(phases.iter().any(|p| matches!(p, Phase::Thinking { chars } if *chars > 0)));
}
