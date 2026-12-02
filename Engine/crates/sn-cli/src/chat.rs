//! `sn chat` — render a chat request with the checkpoint's template (Phase 10.2).
//!
//! Rendering is the half of `/v1/chat/completions` that has nothing to do with the GPU: it turns the
//! `messages` / `tools` / `enable_thinking` fields of a request into the exact prompt the model was
//! trained to continue. Getting it right is a byte-level property, so it is worth having on its own:
//! `Tools/chat-check.py` runs this command over `Docs/golden/chat/` against `Tools/chat-ref`, which
//! evaluates the GGUF's own jinja template.
//!
//! The prompt is written as bytes. With `--out DIR` each input `x.json` becomes `x.prompt` in `DIR`
//! instead of stdout, which is how the corpus reference files are frozen.

use std::io::{Read as _, Write as _};

use sn_core::chat::{self, RenderOpts, Template};
use sn_core::gguf::Gguf;
use sn_core::{Error, Result};

pub fn cmd_chat(argv: &[String], opt_val: impl Fn(&str) -> Option<String>) -> Result<String> {
    // `render` is the only mode so far, and both spellings are accepted; the arguments after it are
    // the request files.
    // `positional` has already dropped the option names, so the file list comes from argv itself:
    // anything that is not an option, and not the value after one.
    const VALUED: [&str; 3] = ["--out", "--model", "--chat-template"];
    let mut after_valued = false;
    let mut args: Vec<&String> = Vec::new();
    for a in argv.iter().skip(1) {
        if a == "--render" || a == "render" {
            continue;
        }
        if a.starts_with('-') {
            after_valued = VALUED.contains(&a.as_str());
            continue;
        }
        if !std::mem::take(&mut after_valued) {
            args.push(a);
        }
    }
    if args.is_empty() && opt_val("--out").is_none() {
        return Err(Error::msg(
            "usage: sn chat --render [--model M] [--chat-template auto|native|chatml] \
             [--out DIR] <request.json>… | -",
        ));
    }
    let mut template = Template::Native;
    let mut out_dir: Option<String> = None;
    let mut files: Vec<String> = Vec::new();
    let mut stdin = false;
    for p in args {
        if p == "-" {
            stdin = true;
        } else {
            files.push(p.clone());
        }
    }
    if let Some(dir) = opt_val("--out") {
        out_dir = Some(dir);
    }
    // auto: trust the native renderer only for a template that is built out of the turn markers it
    // is written in. Anything else is served as plain ChatML, with a warning, because guessing at an
    // unknown template produces a prompt the model was never trained on.
    // `nova.json`'s `chat.template` is what `--chat-template` would otherwise default to.
    let cfg = crate::config::get();
    match opt_val("--chat-template").or_else(|| cfg.text(&["chat", "template"])).as_deref() {
        Some("chatml") => template = Template::Chatml,
        Some("native") => template = Template::Native,
        Some("auto") | None => {
            // With no `--model`, the configured default decides the template too; with neither, the
            // existing ChatML fallback is what runs (a default that does not exist is not an error
            // here, because the template can be named explicitly).
            if let Some(m) = opt_val("--model").or_else(crate::model::implicit) {
                let gg = Gguf::open(&m).map_err(|e| Error::msg(format!("{m}: {e}")))?;
                let t = gg.opt_str("tokenizer.chat_template").unwrap_or("").to_string();
                if !t.contains("im_start") {
                    eprintln!(
                        "sn chat: {m}: its chat_template is not the turn-marker template this \
                         build renders; falling back to ChatML (--chat-template native to force)"
                    );
                    template = Template::Chatml;
                }
            }
        }
        Some(other) => return Err(Error::msg(format!("unknown --chat-template {other}"))),
    }

    let mut inputs: Vec<(String, String)> = Vec::new();
    if stdin {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| Error::msg(format!("stdin: {e}")))?;
        inputs.push(("-".into(), buf));
    }
    for f in &files {
        let text = std::fs::read_to_string(f).map_err(|e| Error::msg(format!("{f}: {e}")))?;
        inputs.push((f.clone(), text));
    }
    if inputs.is_empty() {
        return Err(Error::msg("sn chat --render: no request given"));
    }

    let total = inputs.len();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut rejected = 0usize;
    for (name, text) in inputs {
        let body = sn_core::json::Json::parse(&text)
            .map_err(|e| Error::msg(format!("{name}: {e}")))?;
        let opts: RenderOpts = chat::opts_from_json(&body);
        let opts = RenderOpts {
            template: template.clone(),
            ..opts
        };
        let msgs = chat::messages_from_json(&body)?;
        let tools = chat::tools_from_json(&body);
        match chat::render(&msgs, &tools, &opts) {
            Ok(prompt) => {
                if let Some(dir) = &out_dir {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| Error::msg(format!("{dir}: {e}")))?;
                    let base = name.rsplit('/').next().unwrap_or(&name);
                    let base = base.strip_suffix(".json").unwrap_or(base);
                    let path = format!("{dir}/{base}.prompt");
                    std::fs::write(&path, prompt.as_bytes())
                        .map_err(|e| Error::msg(format!("{path}: {e}")))?;
                } else {
                    out.write_all(prompt.as_bytes())
                        .map_err(|e| Error::msg(format!("stdout: {e}")))?;
                }
            }
            Err(e) => {
                // The template refused the request. `chat-ref` exits 3 for the same thing, and the
                // server turns it into a 400 whose message is this text.
                eprintln!("{name}: {}", e.message());
                rejected += 1;
            }
        }
    }
    // The count goes to stderr, never stdout: with --render the prompt *is* stdout, and a line of
    // prose appended to it would be part of the prompt.
    let rendered = total - rejected;
    eprintln!(
        "sn chat: {rendered} rendered, {rejected} rejected{}",
        out_dir.map(|d| format!(" into {d}")).unwrap_or_default()
    );
    Ok(String::new())
}
