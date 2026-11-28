//! `sn serve` — one GGUF, one port (Phase 10.3).
//!
//! The socket handling lives here and the HTTP semantics live in `sn_serve::handle`, which is a pure
//! function from bytes to a response and is unit-tested without a port. The accept loop is
//! deliberately sequential: this server holds one model and one KV cache, so two requests in flight
//! would be serialized by the engine anyway, and doing it in the accept loop means there is no thread
//! state to reason about. Generation endpoints answer 501 until Phase 10.4 gives them stop ids and
//! samplers; everything else here is what pi's llama.cpp provider asks for before it will use us.

use std::io::{Read as _, Write as _};
use std::net::TcpListener;

use sn_core::bpe::Tokenizer;
use sn_core::gguf::Gguf;
use sn_core::{Error, Result};
use sn_serve::{handle, parse, Info, Request};

const MAX_BODY: usize = 32 << 20;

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

pub fn cmd_serve(
    positional: &[String],
    opt_val: impl Fn(&str) -> Option<String>,
) -> Result<String> {
    let path = positional
        .get(1)
        .cloned()
        .or_else(|| opt_val("--model"))
        .ok_or_else(|| Error::msg("usage: sn serve <model.gguf> [--host H] [--port P]"))?;
    let host = opt_val("--host").unwrap_or_else(|| "127.0.0.1".into());
    let port: u16 = opt_val("--port")
        .unwrap_or_else(|| "8080".into())
        .parse()
        .map_err(|_| Error::msg("--port is not a number"))?;
    let ctx = opt_val("--ctx")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096u32);

    let gg = Gguf::open(&path).map_err(|e| Error::msg(format!("{path}: {e}")))?;
    let tok = Tokenizer::load(&gg)?;
    let id = path.rsplit('/').next().unwrap_or(&path).to_string();
    let info = Info {
        id: id.clone(),
        n_vocab: gg.arr_len("tokenizer.ggml.tokens").unwrap_or(0) as u32,
        n_ctx: ctx,
        n_train_ctx: gg.opt_u32("tokenizer.ggml.n_ctx_train").unwrap_or(ctx),
        add_bos: gg.opt_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        eos_ids: gg
            .opt_u32("tokenizer.ggml.eos_token_id")
            .map(|e| vec![e])
            .unwrap_or_default(),
        generated: format!(
            "super nova, gguf {}",
            gg.opt_str("general.name").unwrap_or("unknown")
        ),
    };

    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| Error::msg(format!("bind {addr}: {e}")))?;
    eprintln!(
        "sn serve: {} ({} tokens) on http://{addr} — Ctrl-C to stop",
        id, info.n_vocab
    );
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("sn serve: accept: {e}");
                continue;
            }
        };
        match request_on(&mut stream) {
            Ok(Some(req)) => {
                let response = handle(&info, &tok, &req);
                eprintln!(
                    "sn serve: {} {} -> {} ({} bytes)",
                    req.method,
                    req.path,
                    response.status,
                    response.body.len()
                );
                let out = response.header().into_bytes()
                    .into_iter()
                    .chain(response.body)
                    .collect::<Vec<u8>>();
                if let Err(e) = stream.write_all(&out) {
                    eprintln!("sn serve: write: {e}");
                }
                let _ = stream.flush();
            }
            Ok(None) => {}
            Err(e) => {
                let response = sn_serve::Response {
                    status: 400,
                    body: format!("{{\"error\":{{\"message\":\"{e}\",\"type\":\"invalid_request_error\"}}}}")
                        .into_bytes(),
                };
                let out = response.header().into_bytes()
                    .into_iter()
                    .chain(response.body)
                    .collect::<Vec<u8>>();
                let _ = stream.write_all(&out);
            }
        }
    }
    Ok(String::new())
}
