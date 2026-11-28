//! `sn tokenize` / `sn detokenize` — the Phase 10.1 text surface.
//!
//! These are the same two calls the served `/tokenize` and `/detokenize` routes make, and they are
//! the tools the Phase 10.1 gate is stated on: `sn tokenize` has to produce the ids `Tools/tok`
//! produces, and `sn detokenize ∘ sn tokenize` has to return the input bytes.
//!
//! Output is written to the process's own stdout rather than returned as a `String`, because a
//! detokenised reply is bytes, not necessarily UTF-8.

use std::io::{Read as _, Write as _};

use sn_core::bpe::Tokenizer;
use sn_core::gguf::Gguf;
use sn_core::{Error, Result};

pub fn cmd_tokenize(
    positional: &[String],
    opt_val: impl Fn(&str) -> Option<String>,
    flag: impl Fn(&str) -> bool,
) -> Result<String> {
    let path = model(positional, &opt_val)?;
    let gg = Gguf::open(&path).map_err(|e| Error::msg(format!("{path}: {e}")))?;
    let tok = Tokenizer::load(&gg)?;

    let files: Vec<String> = positional.iter().skip(2).cloned().collect();
    let inputs = read_inputs(&files)?;
    // Off with --no-parse-special, which is how /tokenize's parse_special=false is asked for.
    let parse_special = !flag("--no-parse-special");

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut total = 0usize;
    for text in &inputs {
        let ids = tok.encode(text, parse_special, false);
        total += ids.len();
        if opt_val("--join").is_some() {
            let joined: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
            let _ = writeln!(out, "{}", joined.join(","));
        } else {
            for id in ids {
                let _ = writeln!(out, "{id}");
            }
        }
    }
    if opt_val("--stats").is_some() {
        eprintln!("{} tokens", total);
    }
    Ok(String::new())
}

pub fn cmd_detokenize(positional: &[String], opt_val: impl Fn(&str) -> Option<String>) -> Result<String> {
    let path = model(positional, &opt_val)?;
    let gg = Gguf::open(&path).map_err(|e| Error::msg(format!("{path}: {e}")))?;
    let tok = Tokenizer::load(&gg)?;

    let files: Vec<String> = positional.iter().skip(2).cloned().collect();
    let inputs = read_inputs(&files)?;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for text in &inputs {
        let ids = parse_ids(text)?;
        out.write_all(&tok.decode(&ids))
            .map_err(|e| Error::msg(format!("stdout: {e}")))?;
    }
    out.flush().ok();
    Ok(String::new())
}

/// `sn tokens --model M` — the vocabulary facts, for the Phase 10.1 checks and for `/props`.
pub fn cmd_tokens(positional: &[String], opt_val: impl Fn(&str) -> Option<String>) -> Result<String> {
    let path = model(positional, &opt_val)?;
    let gg = Gguf::open(&path).map_err(|e| Error::msg(format!("{path}: {e}")))?;
    let tok = Tokenizer::load(&gg)?;
    let v = &tok.vocab;
    let mut s = String::new();
    s.push_str(&format!("{}\n", v.describe()));
    s.push_str(&format!("merges: {}\n", tok.n_merges()));
    for (piece, id) in v.specials() {
        s.push_str(&format!(
            "  special {id}: {:?} kind={:?}\n",
            String::from_utf8_lossy(piece),
            v.kind(*id).unwrap()
        ));
    }
    if let Some(sample) = opt_val("--sample") {
        let ids = tok.encode(sample.as_bytes(), true, false);
        s.push_str(&format!("encode({:?}) = {:?}\n", sample, ids));
        s.push_str(&format!(
            "decode back = {:?}\n",
            String::from_utf8_lossy(&tok.decode(&ids))
        ));
    }
    Ok(s)
}

fn model(positional: &[String], opt_val: &impl Fn(&str) -> Option<String>) -> Result<String> {
    // positional[0] is the subcommand; the model may follow it positionally, as `sn run` allows.
    opt_val("--model")
        .or_else(|| positional.get(1).cloned())
        .ok_or_else(|| Error::msg("tokenize/detokenize need --model <gguf>"))
}

fn read_inputs(files: &[String]) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    if files.is_empty() {
        let mut buf = Vec::new();
        std::io::stdin()
            .read_to_end(&mut buf)
            .map_err(|e| Error::msg(format!("stdin: {e}")))?;
        out.push(buf);
    } else {
        for f in files {
            let bytes = std::fs::read(f).map_err(|e| Error::msg(format!("{f}: {e}")))?;
            out.push(bytes);
        }
    }
    Ok(out)
}

/// Ids in any of the shapes the engine and its tools produce: whitespace or comma separated, with
/// `pos 5 -> 11751` trace lines and `continuation: 11751 13` headers tolerated the way
/// `Tools/detok.c` tolerates them.
fn parse_ids(text: &[u8]) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for line in text.split(|&b| b == b'\n') {
        let owned = String::from_utf8_lossy(line).into_owned();
        let s = match owned.find("->") {
            Some(i) => &owned[i + 2..],
            None => owned.as_str(),
        };
        for tok in s.split(|c: char| !(c.is_ascii_digit() || c == '-')) {
            if tok.is_empty() || tok == "-" {
                continue;
            }
            out.push(
                tok.parse::<u32>()
                    .map_err(|e| Error::msg(format!("bad token id {tok}: {e}")))?,
            );
        }
    }
    Ok(out)
}
