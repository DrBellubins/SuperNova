//! The served path, end to end: an OpenAI-shaped request in, the rendered prompt out of the JSON
//! envelope. The chat corpus is the same 33 requests `Tools/chat-check.py` gates the renderer
//! against, so this checks the layer on top of it — request parsing, routing, the response envelope,
//! and the string encoding of a prompt that is full of non-ASCII text and control pieces.

use sn_core::bpe::Tokenizer;
use sn_core::gguf::Gguf;
use sn_core::json::Json;
use sn_serve::{handle, Info, Request};

fn model() -> Option<(Gguf, Tokenizer)> {
    let p = std::env::var("SUPERNOVA_MODEL").unwrap_or_else(|_| {
        "/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf".into()
    });
    if !std::path::Path::new(&p).exists() {
        return None;
    }
    let gg = Gguf::open(&p).expect("open checkpoint");
    let tok = Tokenizer::load(&gg).expect("tokenizer loads");
    Some((gg, tok))
}

fn post(path: &str, body: &[u8]) -> Request {
    Request {
        method: "POST".into(),
        path: path.into(),
        query: Vec::new(),
        headers: Vec::new(),
        body: body.to_vec(),
    }
}

#[test]
fn the_chat_corpus_round_trips_through_the_http_layer() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let dir = sn_core::paths::resolve_dir("Docs/golden/chat").expect("corpus");
    let info = Info {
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
    };

    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("corpus dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
        .collect();
    files.sort();
    let total = files.len();
    let (mut ok, mut refused, mut at_request_layer) = (0, 0, 0);
    for path in files {
        let body = std::fs::read(&path).expect("request");
        // The corpus records what the template does; the server checks the request first, and the
        // reference's checks (a continuation next to a generation prompt, a continuation of a turn
        // with calls) refuse some of those requests before the template ever sees them. Both answers
        // are correct at their own layer, so the test distinguishes them.
        let envelope_in = Json::parse(std::str::from_utf8(&body).unwrap()).unwrap();
        let checked = sn_core::chat::messages_from_json(&envelope_in)
            .map(|m| sn_core::chat::check_request(&m, &sn_core::chat::opts_from_json(&envelope_in)).is_err())
            .unwrap_or(false);
        let response = handle(&info, &tok, &post("/apply-template", &body));
        let envelope = Json::parse(std::str::from_utf8(&response.body).expect("utf-8 json"))
            .expect("the response is JSON");
        if response.status == 200 {
            let want = std::fs::read(path.with_extension("prompt")).expect("frozen prompt");
            let got = envelope
                .get("prompt")
                .and_then(|p| p.as_str())
                .expect("a prompt field")
                .as_bytes()
                .to_vec();
            assert_eq!(got, want, "{}: the served prompt differs", path.display());
            ok += 1;
        } else {
            assert_eq!(response.status, 400, "{}: unexpected status", path.display());
            assert!(
                envelope.at(&["error", "message"]).is_some(),
                "{}: no error message",
                path.display()
            );
            if !checked {
                assert!(
                    path.with_extension("reject").exists(),
                    "{}: refused at the template layer, but the reference renders",
                    path.display()
                );
                refused += 1;
            } else {
                at_request_layer += 1;
            }
        }
    }
    assert_eq!(
        ok + refused + at_request_layer,
        total,
        "a corpus case was neither served nor refused at a known layer"
    );
    assert!(
        ok >= 23 && refused >= 5 && at_request_layer >= 4,
        "{ok} served, {refused} template refusals, {at_request_layer} request refusals"
    );
    eprintln!(
        "served template: {ok} prompts identical through JSON, {refused} template 400s,          {at_request_layer} request-layer 400s"
    );
}

#[test]
fn the_meta_endpoints_answer_what_a_client_needs_to_start() {
    let Some((gg, tok)) = model() else {
        eprintln!("no checkpoint, nothing to serve");
        return;
    };
    let info = Info {
        id: "m.gguf".into(),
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
    };
    let r = handle(&info, &tok, &Request { method: "GET".into(), path: "/health".into(), query: vec![], headers: Vec::new(), body: vec![] });
    assert_eq!((r.status, r.body.as_slice()), (200, b"OK".as_ref()));

    let r = handle(&info, &tok, &Request { method: "GET".into(), path: "/v1/models".into(), query: vec![], headers: Vec::new(), body: vec![] });
    let j = Json::parse(std::str::from_utf8(&r.body).unwrap()).unwrap();
    assert_eq!(j.at(&["data", "0", "id"]).and_then(|v| v.as_str()), Some("m.gguf"));

    let r = handle(&info, &tok, &Request { method: "GET".into(), path: "/props".into(), query: vec![], headers: Vec::new(), body: vec![] });
    let j = Json::parse(std::str::from_utf8(&r.body).unwrap()).unwrap();
    assert_eq!(
        j.at(&["eos", "0"]).and_then(|v| v.as_u32()),
        Some(gg.opt_u32("tokenizer.ggml.eos_token_id").unwrap())
    );

    // /tokenize and /detokenize are the pair pi's provider uses to drive a classifier: ids in,
    // bytes out, ids back. They have to be inverse in the same call.
    let body = br#"{"content":"a b"}"#;
    let ids = Json::parse(
        std::str::from_utf8(&handle(&info, &tok, &post("/tokenize", body)).body).unwrap(),
    )
    .unwrap();
    let n = ids.get("n_tokens").and_then(|v| v.as_usize()).unwrap();
    assert!(n >= 1);
    let back = handle(
        &info,
        &tok,
        &post("/detokenize", format!("{{\"tokens\":{}}}", ids.get("tokens").unwrap().dump()).as_bytes()),
    );
    let back = Json::parse(std::str::from_utf8(&back.body).unwrap()).unwrap();
    assert_eq!(back.get("content").and_then(|v| v.as_str()), Some("a b"));
}
