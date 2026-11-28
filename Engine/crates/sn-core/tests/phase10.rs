//! Phase 10.1 — the GGUF tokenizer against its frozen oracle.
//!
//! `Docs/golden/text/ids.tsv` holds the ids `Tools/tok` (libllama) produced for every file of the
//! text corpus, in both `parse_special` modes; `Tools/text-check.py` regenerates it and also runs
//! the live comparison. What is checked here is what a CI box without the fork's shared libraries
//! can still check:
//!
//! * every corpus file tokenises to the frozen ids, byte for byte, in both flag modes;
//! * `decode(encode(x)) == x` for every file — detokenisation is total;
//! * the vocabulary facts the rest of the phase is written against (counts, the special table,
//!   which ids stop a reply), so a silently different file is caught here rather than at `/chat`.

use sn_core::bpe::Tokenizer;
use sn_core::gguf::Gguf;
use sn_core::paths::resolve_file;
use sn_core::vocab::Kind;

fn model_path() -> Option<String> {
    let p = std::env::var("SUPERNOVA_MODEL")
        .unwrap_or_else(|_| "/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf".into());
    std::path::Path::new(&p).exists().then_some(p)
}

/// One open model + tokenizer, shared by the checks in this file the way a server shares one.
fn engine() -> Option<(Gguf, Tokenizer)> {
    let path = model_path()?;
    let gg = Gguf::open(&path).expect("open checkpoint");
    let tok = Tokenizer::load(&gg).expect("tokenizer loads");
    Some((gg, tok))
}

fn frozen_rows() -> Vec<(String, Vec<u32>)> {
    let path = resolve_file("Docs/golden/text/ids.tsv").expect("Docs/golden/text/ids.tsv is part of the corpus");
    let text = std::fs::read_to_string(&path).expect("read ids.tsv");
    let mut out = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let (name, ids) = line.split_once('\t').expect("name<TAB>ids");
        out.push((
            name.to_string(),
            ids.split(',').filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect(),
        ));
    }
    out
}

fn corpus_bytes(name: &str) -> Vec<u8> {
    let name = name.split('#').next().unwrap(); // the "#ps=0" rows share their file
    let path = resolve_file(name).expect("corpus file");
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {name}: {e}"))
}

#[test]
fn corpus_ids_match_the_frozen_oracle_in_both_flag_modes() {
    let Some((_, tok)) = engine() else {
        eprintln!("skip: checkpoint not present (set SUPERNOVA_MODEL)");
        return;
    };
    let rows = frozen_rows();
    assert!(rows.len() >= 30, "the corpus should cover both flag modes");
    let mut checked = 0usize;
    for (name, want) in &rows {
        let text = corpus_bytes(name);
        let parse_special = !name.ends_with("#ps=0");
        let got = tok.encode(&text, parse_special, false);
        assert_eq!(
            got.len(),
            want.len(),
            "{name}: {} ids vs {} in the frozen oracle",
            got.len(),
            want.len()
        );
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g, w, "{name}: id {i} differs: engine {g}, oracle {w}");
        }
        checked += got.len();
    }
    eprintln!("{checked} ids match the frozen oracle across {} rows", rows.len());
}

#[test]
fn detokenising_the_corpus_returns_its_bytes() {
    let Some((_, tok)) = engine() else {
        eprintln!("skip: checkpoint not present (set SUPERNOVA_MODEL)");
        return;
    };
    for (name, want) in frozen_rows() {
        if name.ends_with("#ps=0") {
            continue; // the same ids, already round-tripped by their parse_special=true row
        }
        let text = corpus_bytes(&name);
        let ids = tok.encode(&text, true, false);
        assert_eq!(ids, want, "{name}: engine and oracle disagree before the round trip");
        let back = tok.decode(&ids);
        assert_eq!(back, text, "{name}: decode(encode(x)) != x");
    }
}

/// The pinned vocabulary facts of design-plan §10.1. Each one is read from the file, not assumed;
/// if a future checkpoint differs, this test says so before a served turn is wrong.
#[test]
fn vocabulary_facts_are_pinned() {
    let Some((gg, tok)) = engine() else {
        eprintln!("skip: checkpoint not present (set SUPERNOVA_MODEL)");
        return;
    };
    let v = &tok.vocab;
    assert_eq!(v.n_vocab, 248_320);
    assert_eq!(v.n_tokens(), 248_320);
    assert_eq!(gg.arr_len("tokenizer.ggml.merges"), Some(247_587));
    assert_eq!(tok.n_merges(), 247_587, "every merge line is a distinct rule");
    assert_eq!(v.model, "gpt2");
    assert_eq!(v.pre, "qwen35");
    assert!(!v.add_bos, "add_bos_token = 0: a prompt never grows a BOS");
    assert!(!v.add_eos);
    assert_eq!(v.eos, 248_046, "eos_token_id = <|im_end|>");
    assert_eq!(v.pad, 248_044);
    assert_eq!(v.bos, -1, "no bos_token_id in the file");
    assert!(v.nfc, "the file asks for NFC; the BPE path does not apply it (see Vocab::nfc)");
    assert!(!v.clean_spaces);

    // The USER_DEFINED set is the set a *reply* is built out of.
    for (id, name) in [
        (248_058u32, "<tool_call>"),
        (248_059, "</tool_call>"),
        (248_066, "<tool_response>"),
        (248_067, "</tool_response>"),
        (248_068, "<think>"),
        (248_069, "</think>"),
    ] {
        assert_eq!(v.kind(id), Some(Kind::UserDefined), "{name}");
        assert_eq!(v.piece(id).unwrap(), name.as_bytes(), "{name}");
        assert_eq!(v.special_id(name), Some(id), "{name} is one token");
        assert_eq!(tok.encode(name.as_bytes(), true, false), vec![id], "{name} never merges");
        assert_eq!(v.piece_bytes(id), name.as_bytes(), "{name} reads back literally");
    }
    for id in [248_044u32, 248_045, 248_046, 248_053, 248_054, 248_055, 248_056, 248_057] {
        assert_eq!(v.kind(id), Some(Kind::Control), "control token {id}");
    }

    // Every id yields bytes, so a reply can always be read.
    assert!(v.stop_ids().contains(&(v.eos as u32)));
    let mut byte_tokens = 0usize;
    for id in 0..v.n_vocab {
        match v.kind(id) {
            Some(Kind::Byte) => {
                byte_tokens += 1;
                assert_eq!(v.piece_bytes(id).len(), 1, "byte token {id} yields one byte");
            }
            _ => assert!(!v.piece_bytes(id).is_empty() || v.piece(id).unwrap().is_empty()),
        }
    }
    assert_eq!(byte_tokens, 243, "tokens 248077..=248319 are the BYTE class");
}

/// `parse_special` is the /tokenize flag: with it off, CONTROL markers are ordinary text and
/// USER_DEFINED markers are still single tokens. Frozen in `ids.tsv` as the `#ps=0` rows; the
/// oracle side of both is `Tools/tok --no-parse-special`.
#[test]
fn parse_special_switches_control_markers_only() {
    let Some((_, tok)) = engine() else {
        eprintln!("skip: checkpoint not present (set SUPERNOVA_MODEL)");
        return;
    };
    for (marker, id) in [("<|im_start|>", 248_045u32), ("<|endoftext|>", 248_044)] {
        assert_eq!(tok.encode(marker.as_bytes(), true, false), vec![id], "{marker} on");
        let off = tok.encode(marker.as_bytes(), false, false);
        assert_ne!(off, vec![id], "{marker} off must be text");
        assert_eq!(
            tok.decode(&off),
            marker.as_bytes(),
            "{marker} off still round-trips"
        );
    }
    for marker in ["<think>", "<tool_call>"] {
        let on = tok.encode(marker.as_bytes(), true, false);
        let off = tok.encode(marker.as_bytes(), false, false);
        assert_eq!(on, off, "{marker} is USER_DEFINED: matched in both modes");
    }
}

// ---------------------------------------------------------------------------------------------
// 10.2 — the chat template against its frozen reference
// ---------------------------------------------------------------------------------------------

/// Every request in `Docs/golden/chat/` and the bytes `Tools/chat-ref` renders for it, or the fact
/// that the reference refuses it. Producing those files is `Tools/chat-check.py --freeze`; checking
/// them here is what CI runs without the fork.
///
/// `sn_core::chat::render` is called directly rather than through `render_request`, because these
/// files record what the *template* does; the reference server's own request checks (a continuation
/// next to tool calls, two assistant turns at the end) sit in `check_request` and are checked below.
#[test]
fn chat_corpus_matches_the_frozen_prompts() {
    let dir = sn_core::paths::resolve_dir("Docs/golden/chat").expect("Docs/golden/chat is part of the corpus");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .expect("read corpus dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|e| e == "json").unwrap_or(false))
        .collect();
    files.sort();
    assert!(files.len() >= 33, "the chat corpus is only {} cases", files.len());

    let (mut rendered, mut refused) = (0usize, 0usize);
    for path in files {
        let stem = path.with_extension("");
        let body =
            sn_core::json::Json::parse(&std::fs::read_to_string(&path).expect("read request"))
                .expect("the corpus requests are valid JSON");
        let want_prompt = std::fs::read(stem.with_extension("prompt"));
        let want_reject = std::path::Path::new(&stem.with_extension("reject")).exists();

        // A request the message parser itself refuses (case 18) and one the template refuses (case
        // 30) are the same thing to the caller: no prompt, and an error message.
        let outcome = sn_core::chat::messages_from_json(&body)
            .map(|msgs| {
                let opts = sn_core::chat::opts_from_json(&body);
                let tools = sn_core::chat::tools_from_json(&body);
                sn_core::chat::render(&msgs, &tools, &opts)
            })
            .map_err(|e| e.to_string());

        match outcome {
            Ok(Ok(got)) => {
                let want = want_prompt.unwrap_or_else(|_| {
                    panic!("{}: we render {} bytes, the reference refuses", path.display(), got.len())
                });
                assert_eq!(
                    got.as_bytes(),
                    want.as_slice(),
                    "{}: {} bytes vs {}",
                    path.display(),
                    got.len(),
                    want.len()
                );
                rendered += 1;
            }
            Ok(Err(e)) => {
                assert!(
                    want_reject,
                    "{}: refused ({}), but the reference renders",
                    path.display(),
                    e.message()
                );
                refused += 1;
            }
            Err(e) => {
                assert!(want_reject, "{}: parse refused ({e}), but the reference renders", path.display());
                refused += 1;
            }
        }
    }
    assert!(rendered >= 27 && refused >= 6, "{rendered} rendered / {refused} refused");
    eprintln!("chat corpus: {rendered} prompts byte-identical, {refused} refusals match");
}

/// What the reference server says before it renders anything (server-common.cpp:1594). These strings
/// are the contract an OpenAI client sees, so they are checked verbatim.
#[test]
fn the_servers_request_checks_use_the_references_words() {
    use sn_core::chat::{check_request, ChatError, Msg, RenderOpts};
    let m = |role: &str, calls: usize| Msg {
        role: role.into(),
        content: "x".into(),
        calls: (0..calls).map(|_| Default::default()).collect(),
        ..Default::default()
    };
    let o = |cont: bool, gen: bool| RenderOpts {
        continue_final: cont,
        add_generation_prompt: gen,
        ..Default::default()
    };
    let e = check_request(&[m("user", 0)], &o(true, true)).unwrap_err();
    assert_eq!(
        e.message(),
        "Cannot set both add_generation_prompt and continue_final_message to true."
    );
    let e = check_request(&[m("user", 0), m("assistant", 1)], &o(true, false)).unwrap_err();
    assert_eq!(
        e.message(),
        "Cannot continue an assistant message that contains tool calls."
    );
    let e = check_request(&[m("assistant", 0), m("assistant", 0)], &o(true, false)).unwrap_err();
    assert_eq!(
        e.message(),
        "Cannot have 2 or more assistant messages at the end of the list."
    );
    assert!(check_request(&[m("user", 0), m("assistant", 0)], &o(true, false)).is_ok());
    let _ = ChatError::NoMessages;
}
