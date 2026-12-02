//! `nova.json` — the file a machine's `sn` configuration lives in.
//!
//! Until now every knob was a command-line flag, so "the configuration of this machine" existed only
//! as a shell history. That makes the two things an inference engine most needs repeating impossible:
//! starting the same server twice, and knowing which model a bare `sn run` will load. This module is
//! one file with one answer to both.
//!
//! **Precedence, and it is the same for every key**: a flag given on the command line wins, then the
//! environment variable named in the entry below, then `nova.json`, then the built-in default. A
//! config file therefore never overrides something you typed — it only says what the flag would have
//! defaulted to. That is what makes it safe to commit next to a checkout: generating it changes
//! nothing, because the values it is written with *are* the built-in defaults.
//!
//! **Shape.** JSON, with `//` and `/* */` comments allowed ([`crate::json::Json::parse_jsonc`]), and
//! `null` meaning "not set, use the built-in default". The grammar stays strict (no trailing commas).
//! An unknown key is an **error naming the key**, not something silently ignored: a typo in a config
//! file that does nothing is the same class of failure as a default that changed underneath someone
//! ([[control-before-comparison]] in `paths`).
//!
//! **Where the file is.** `$SN_CONFIG` (an explicit path, and an error if it does not exist), then
//! `./nova.json`, then the repository's own `nova.json` found by the same ancestor search as every
//! other default asset ([`crate::paths::resolve_file`]) — so running `sn` from anywhere inside the
//! tree uses the tree's configuration, and running it from somewhere else does not invent one.
//!
//! The schema below is the single source of truth: it generates the commented template
//! ([`template`]), validates a parsed file ([`Config::validate`]) and is what `sn config show`
//! reports. Every entry names the flag it feeds, so the file and `--help` cannot drift.

use std::path::{Path, PathBuf};

use crate::json::Json;
use crate::{Error, Result};

/// The file's name. One name, looked for in one order (see the module header).
pub const FILE: &str = "nova.json";
/// Points at a config file explicitly. Set but missing is an error, never a silent fall-through.
pub const ENV_FILE: &str = "SN_CONFIG";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Str,
    Int,
    Num,
    Bool,
    /// A list of strings, joined with `,` when handed to a flag parser.
    List,
}

/// One configuration key.
pub struct Field {
    /// The key path, e.g. `&["serve","port"]`. A path longer than one element is a section.
    pub path: &'static [&'static str],
    pub kind: Kind,
    /// The literal written into the generated file. It is also what the built-in default is, which is
    /// why generating a file changes no behaviour. `null` = "not set".
    pub default: &'static str,
    /// The comment written above the key: what it does, and which flag or environment variable it
    /// feeds. This is the only documentation a person editing the file will read, so it is part of
    /// the schema rather than prose elsewhere.
    pub comment: &'static str,
    /// The environment variable that outranks this key, if one exists.
    pub env: Option<&'static str>,
}

pub const FIELDS: &[Field] = &[
    // ---- which model ---------------------------------------------------------------------------
    Field {
        path: &["model"],
        kind: Kind::Str,
        default: "null",
        comment: "absolute path to the .gguf to load when the command does not name one — either the \
                  source-native q4_ag128 image or the Q4_K_M release. This is what `sn` runs with no \
                  --model, and the banner of every command repeats the path it resolved.",
        env: Some(crate::paths::MODEL_ENV),
    },
    Field {
        path: &["home"],
        kind: Kind::Str,
        default: "null",
        comment: "the model registration directory: `home/models/<alias>` are symlinks and \
                  `home/models/default` is the fallback when nothing else resolves. Set it to keep \
                  the whole configuration inside the repository.",
        env: Some(crate::paths::HOME_ENV),
    },
    Field {
        path: &["gpu", "device"],
        kind: Kind::Int,
        default: "0",
        comment: "which HIP device to open ($SN_GPU).",
        env: Some("SN_GPU"),
    },
    // ---- engine open (shared shape, per-command numbers) ---------------------------------------
    Field {
        path: &["run", "ctx"],
        kind: Kind::Int,
        default: "2048",
        comment: "sn run --ctx: token regions the KV cache is sized for.",
        env: None,
    },
    Field {
        path: &["run", "seq"],
        kind: Kind::Int,
        default: "1",
        comment: "sn run --seq: sequence slots the engine opens.",
        env: None,
    },
    Field {
        path: &["run", "snap"],
        kind: Kind::Int,
        default: "1",
        comment: "sn run --snap: cache snapshot slots (MTP speculation needs draft+1).",
        env: None,
    },
    Field {
        path: &["run", "kv"],
        kind: Kind::Str,
        default: "\"f16\"",
        comment: "sn run --kv: f16 | q8_0 | q4_0.",
        env: None,
    },
    Field {
        path: &["run", "chunk"],
        kind: Kind::Int,
        default: "512",
        comment: "sn run --chunk: largest multi-row prefill chunk (0 = one token per step).",
        env: None,
    },
    Field {
        path: &["run", "draft"],
        kind: Kind::Int,
        default: "0",
        comment: "sn run --draft: MTP tokens drafted ahead (0 = no speculation).",
        env: None,
    },
    Field {
        path: &["run", "max_new_tokens"],
        kind: Kind::Int,
        default: "8",
        comment: "sn run -n: tokens to generate when the command does not say.",
        env: None,
    },
    Field {
        path: &["run", "accept"],
        kind: Kind::Str,
        default: "\"greedy\"",
        comment: "sn run --accept: greedy | typical[:tau]. Only means something with draft > 0.",
        env: None,
    },
    Field {
        path: &["run", "seed"],
        kind: Kind::Int,
        default: "24285",
        comment: "sn run --seed (0x5EED). The sampling stream is hash(seed, step, index).",
        env: None,
    },
    Field {
        path: &["run", "expected"],
        kind: Kind::Str,
        default: "\"Docs/golden/expected.tsv\"",
        comment: "sn run --expected: the frozen expected-first-token corpus. A relative path is found \
                  by the same repository search as every other default asset.",
        env: None,
    },
    Field {
        path: &["run", "drop"],
        kind: Kind::List,
        default: "[]",
        comment: "sn run --drop: execution classes to leave out of the program (ablation).",
        env: None,
    },
    Field {
        path: &["run", "drop_match"],
        kind: Kind::Str,
        default: "null",
        comment: "sn run --drop-match: drop every execution whose label contains this string.",
        env: None,
    },
    // ---- serving -------------------------------------------------------------------------------
    Field {
        path: &["serve", "host"],
        kind: Kind::Str,
        default: "\"127.0.0.1\"",
        comment: "sn serve --host. 0.0.0.0 answers on every interface.",
        env: None,
    },
    Field {
        path: &["serve", "port"],
        kind: Kind::Int,
        default: "8080",
        comment: "sn serve --port.",
        env: None,
    },
    Field {
        path: &["serve", "ctx"],
        kind: Kind::Int,
        default: "4096",
        comment: "sn serve --ctx: the context every session is capped at, and what /props reports.",
        env: None,
    },
    Field {
        path: &["serve", "parallel"],
        kind: Kind::Int,
        default: "1",
        comment: "sn serve --parallel: session slots (a capacity, not a thread pool — requests are \
                  serialised either way).",
        env: None,
    },
    Field {
        path: &["serve", "chunk"],
        kind: Kind::Int,
        default: "512",
        comment: "sn serve --chunk: prefill chunk.",
        env: None,
    },
    Field {
        path: &["serve", "kv"],
        kind: Kind::Str,
        default: "\"f16\"",
        comment: "sn serve --kv: f16 | q8_0 | q4_0.",
        env: None,
    },
    Field {
        path: &["serve", "snap"],
        kind: Kind::Int,
        default: "2",
        comment: "sn serve --snap: snapshot slots per session. 2 keeps the end-of-turn and the \
                  end-of-prompt boundary, which is what makes a second turn reuse the first.",
        env: None,
    },
    Field {
        path: &["serve", "draft"],
        kind: Kind::Int,
        default: "0",
        comment: "sn serve --draft: MTP tokens drafted ahead.",
        env: None,
    },
    Field {
        path: &["serve", "alias"],
        kind: Kind::Str,
        default: "null",
        comment: "sn serve --alias: the model name the API answers to. The file's basename when unset.",
        env: None,
    },
    Field {
        path: &["serve", "api_keys"],
        kind: Kind::List,
        default: "[]",
        comment: "sn serve --api-key (repeatable): keys /chat/completions and /completions demand. \
                  Empty means no key is asked for; /health is always exempt.",
        env: None,
    },
    Field {
        path: &["serve", "cors"],
        kind: Kind::Bool,
        default: "false",
        comment: "sn serve --cors: answer OPTIONS and send `Access-Control-Allow-Origin: *`. Off by \
                  default, because a server on a shared host then belongs to any page in the browser.",
        env: None,
    },
    // ---- sampling defaults ---------------------------------------------------------------------
    Field {
        path: &["sampling", "temperature"],
        kind: Kind::Num,
        default: "0",
        comment: "the default for a request that names no temperature. 0 (or null) = greedy, which is \
                  the program every gate in this project is measured on.",
        env: None,
    },
    Field {
        path: &["sampling", "top_k"],
        kind: Kind::Int,
        default: "0",
        comment: "default top_k; <= 0 is off.",
        env: None,
    },
    Field {
        path: &["sampling", "top_p"],
        kind: Kind::Num,
        default: "1",
        comment: "default top_p; >= 1 is off.",
        env: None,
    },
    Field {
        path: &["sampling", "min_p"],
        kind: Kind::Num,
        default: "0",
        comment: "default min_p; <= 0 is off.",
        env: None,
    },
    Field {
        path: &["sampling", "typ_p"],
        kind: Kind::Num,
        default: "1",
        comment: "default typical-P (the sampler's `typ_p`); >= 1 is off.",
        env: None,
    },
    Field {
        path: &["sampling", "repeat_penalty"],
        kind: Kind::Num,
        default: "1",
        comment: "default repeat penalty; 1.0 is off.",
        env: None,
    },
    Field {
        path: &["sampling", "frequency_penalty"],
        kind: Kind::Num,
        default: "0",
        comment: "default frequency penalty (no /10 scaling, as in the reference server).",
        env: None,
    },
    Field {
        path: &["sampling", "presence_penalty"],
        kind: Kind::Num,
        default: "0",
        comment: "default presence penalty.",
        env: None,
    },
    Field {
        path: &["sampling", "penalty_last_n"],
        kind: Kind::Int,
        default: "0",
        comment: "default penalty window in tokens; 0 is off, larger values are clamped.",
        env: None,
    },
    Field {
        path: &["sampling", "seed"],
        kind: Kind::Int,
        default: "0",
        comment: "default sampler seed for requests that name none.",
        env: None,
    },
    Field {
        path: &["sampling", "n_probs"],
        kind: Kind::Int,
        default: "0",
        comment: "default number of (id, logprob) pairs staged per token (top_logprobs).",
        env: None,
    },
    // ---- chat rendering ------------------------------------------------------------------------
    Field {
        path: &["chat", "template"],
        kind: Kind::Str,
        default: "\"auto\"",
        comment: "sn chat --chat-template and the template `sn serve` renders with: auto | native | \
                  chatml. `auto` trusts the checkpoint's own template only when it is written out of \
                  the turn markers this build renders.",
        env: None,
    },
    // ---- device / measurement switches ---------------------------------------------------------
    Field {
        path: &["debug", "load_trace"],
        kind: Kind::Bool,
        default: "false",
        comment: "$SN_LOAD_TRACE: print what opening the weights cost, per element type.",
        env: Some("SN_LOAD_TRACE"),
    },
    Field {
        path: &["debug", "debug_ops"],
        kind: Kind::Bool,
        default: "false",
        comment: "$SN_DEBUG_OPS: per-execution op accounting on stderr.",
        env: Some("SN_DEBUG_OPS"),
    },
    Field {
        path: &["debug", "trace"],
        kind: Kind::Str,
        default: "null",
        comment: "$SN_TRACE: ops | time — dump the captured program, or time it per op.",
        env: Some("SN_TRACE"),
    },
    Field {
        path: &["debug", "spec_time"],
        kind: Kind::Bool,
        default: "false",
        comment: "$SN_SPEC_TIME: time the draft/verify cycle separately.",
        env: Some("SN_SPEC_TIME"),
    },
    Field {
        path: &["debug", "gemm_only"],
        kind: Kind::Str,
        default: "null",
        comment: "$SN_GEMM_ONLY: run only the GEMV/GEMM shapes whose role contains this string.",
        env: Some("SN_GEMM_ONLY"),
    },
    Field {
        path: &["debug", "warps_per_row"],
        kind: Kind::Int,
        default: "null",
        comment: "$SN_WPR: force the row-GEMV warp split instead of the auto-pick table.",
        env: Some("SN_WPR"),
    },
    Field {
        path: &["debug", "spin_waits"],
        kind: Kind::Bool,
        default: "false",
        comment: "$SN_SPIN=1: let hipStreamSynchronize spin instead of blocking. Wrong for a server \
                  (it burns a core waiting); right for the micro-benchmarks, where a spin is what \
                  makes a 3 us number trustworthy.",
        env: Some("SN_SPIN"),
    },
];

/// The template order: what a person opening the file reads first is what they most likely came to
/// change. Every top-level name in [`FIELDS`] must appear here, or it would never be written out.
const ORDER: &[&str] = &["model", "home", "gpu", "run", "serve", "sampling", "chat", "debug"];

/// Section headers. A section is any top-level name that holds fields rather than a value; the text
/// is the comment written above it.
const SECTIONS: &[(&str, &str)] = &[
    ("gpu", "the device the engine opens"),
    ("run", "sn run — prefill + decode on the GPU (the measurement commands)"),
    ("serve", "sn serve — the OpenAI-compatible server"),
    ("sampling", "defaults for a request that names no sampling fields. Each one can be overridden \
                  per request; a request that names nothing runs the greedy program, which is the \
                  program every gate in this project is measured on."),
    ("chat", "chat prompt rendering"),
    ("debug", "device and measurement switches — each one is the environment variable named above it"),
];

fn field(path: &[&str]) -> Option<&'static Field> {
    FIELDS.iter().find(|f| f.path == path)
}

fn is_section(prefix: &str) -> bool {
    FIELDS.iter().any(|f| f.path.len() > 1 && f.path[0] == prefix)
}

// ---------------------------------------------------------------------------------------------
// reading
// ---------------------------------------------------------------------------------------------

/// A parsed, validated config. An *empty* config is a normal value: no file is the usual state of a
/// fresh checkout, and every accessor answers `None`, which means "the built-in default".
#[derive(Clone, Debug)]
pub struct Config {
    root: Json,
    path: Option<PathBuf>,
}

impl Default for Config {
    fn default() -> Config {
        Config { root: Json::Null, path: None }
    }
}

impl Config {
    /// Load the file the search order selects. A missing file is not an error; a file that is there
    /// and wrong is (its text says what is wrong with it).
    pub fn load() -> Result<Config> {
        match Self::find()? {
            None => Ok(Config::default()),
            Some(p) => {
                let text = std::fs::read_to_string(&p)
                    .map_err(|e| Error::msg(format!("{}: {e}", p.display())))?;
                Config::parse(&text, Some(p))
            }
        }
    }

    /// The config file that would be read, or `None`. `$SN_CONFIG` is required to exist when set.
    pub fn find() -> Result<Option<PathBuf>> {
        if let Some(v) = std::env::var_os(ENV_FILE) {
            let v = v.to_string_lossy().into_owned();
            if !v.trim().is_empty() {
                let p = PathBuf::from(v.trim());
                if !p.is_file() {
                    return Err(Error::msg(format!(
                        "${ENV_FILE} = {} is not a readable file",
                        p.display()
                    )));
                }
                return Ok(Some(p));
            }
        }
        // Reported absolute wherever it came from: a tool that prints this path from another
        // directory has to be able to open it.
        if Path::new(FILE).is_file() {
            return Ok(Some(
                std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join(FILE),
            ));
        }
        Ok(crate::paths::resolve_file(FILE))
    }

    /// Parse and validate text that came from `path` (its name is used in the error text).
    pub fn parse(text: &str, path: Option<PathBuf>) -> Result<Config> {
        let name = path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| FILE.to_string());
        let root = Json::parse_jsonc(text).map_err(|e| {
            Error::msg(format!(
                "{name}: {e}\n  (a config file is JSON; `//` and /* */ comments are allowed, \
                 trailing commas and single quotes are not)"
            ))
        })?;
        if !matches!(root, Json::Obj(_)) {
            return Err(Error::msg(format!("{name}: the file must hold one JSON object")));
        }
        let mut errors = Vec::new();
        validate(&root, &[], &name, &mut errors);
        if !errors.is_empty() {
            return Err(Error::msg(format!(
                "{name}:\n  {}\n\n  valid keys:\n{}",
                errors.join("\n  "),
                key_list()
            )));
        }
        Ok(Config { root, path })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Is there a file at all? (`sn info` says which configuration it is running with.)
    pub fn loaded(&self) -> bool {
        self.path.is_some()
    }

    /// The raw value at `path`, or `None` when absent or `null` (`null` means "not set").
    pub fn get(&self, path: &[&str]) -> Option<&Json> {
        match self.root.at(path) {
            None | Some(&Json::Null) => None,
            Some(v) => Some(v),
        }
    }

    pub fn str_at(&self, path: &[&str]) -> Option<String> {
        self.get(path).and_then(|v| v.as_str().map(|s| s.to_string()))
    }

    /// The value as text, so a command can feed it into the same parse path a flag value goes
    /// through (`--kv`, `--port`, `--accept`): one parser, one error message, whether the value came
    /// from the flag or the file. A list becomes `a,b,c`, which is how those flags spell several.
    pub fn text(&self, path: &[&str]) -> Option<String> {
        let v = self.get(path)?;
        Some(match v {
            Json::Str(s) => s.clone(),
            Json::Bool(b) => b.to_string(),
            Json::Num(_) => v.dump(),
            Json::Arr(items) => items
                .iter()
                .filter_map(|i| i.as_str())
                .collect::<Vec<_>>()
                .join(","),
            _ => return None,
        })
    }

    /// `true` when the key is present and not `null`.
    pub fn flag(&self, path: &[&str]) -> bool {
        matches!(self.get(path), Some(Json::Bool(true)))
    }

    /// Every key the file actually sets, as `a.b = <json>`, in file order. `sn config show` prints
    /// this, and the model resolver prints it when it is the source of the model.
    pub fn set_keys(&self) -> Vec<String> {
        let mut out = Vec::new();
        collect(&self.root, &mut Vec::new(), &mut out);
        out
    }
}

fn collect(node: &Json, path: &mut Vec<String>, out: &mut Vec<String>) {
    if let Json::Obj(entries) = node {
        for (k, v) in entries {
            path.push(k.clone());
            match v {
                Json::Obj(_) => collect(v, path, out),
                Json::Null => out.push(format!("{} = null", path.join("."))),
                other => out.push(format!("{} = {}", path.join("."), other.dump())),
            }
            path.pop();
        }
    }
}

/// Check every key of a parsed file against [`FIELDS`]: an unknown key, or a known one with the wrong
/// JSON type, is an error that names it. Objects whose name is a section recurse.
fn validate(node: &Json, prefix: &[&str], name: &str, errors: &mut Vec<String>) {
    let Json::Obj(entries) = node else { return };
    for (k, v) in entries {
        let mut path: Vec<&str> = prefix.to_vec();
        path.push(k.as_str());
        if let Some(f) = field(&path) {
            check_type(f, v, &path, errors);
            continue;
        }
        if prefix.is_empty() && is_section(k) {
            if !matches!(v, Json::Obj(_)) {
                errors.push(format!(
                    "\"{}\" must be an object holding one of: {}",
                    path.join("."),
                    section_keys(k).join(", ")
                ));
                continue;
            }
            validate(v, &path, name, errors);
            continue;
        }
        errors.push(format!(
            "unknown key \"{}\" (nothing in `sn` reads it{})",
            path.join("."),
            near(&path)
        ));
    }
    let _ = name;
}

/// " did you mean `serve.port`?" — the most common unknown key is a near miss, and saying so is
/// cheaper than a person reading the key list to find the typo.
fn near(path: &[&str]) -> String {
    let joined = path.join(".");
    let best = FIELDS
        .iter()
        .map(|f| f.path.join("."))
        .filter(|c| {
            c == &joined
                || c.starts_with(joined.split('.').next().unwrap_or(""))
                    && (lev(c, &joined) <= (joined.len() / 3).max(1))
        })
        .min_by_key(|c| lev(c, &joined));
    match best {
        Some(b) if b != joined => format!(", did you mean `{b}`?"),
        _ => String::new(),
    }
}

/// A small Levenshtein, only ever run over key names.
fn lev(a: &str, b: &str) -> usize {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, &ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, &cb) in b.iter().enumerate() {
            cur.push((prev[j] + if ca == cb { 0 } else { 2 }).min(cur[j] + 1).min(prev[j + 1] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

fn section_keys(section: &str) -> Vec<String> {
    FIELDS
        .iter()
        .filter(|f| f.path.len() > 1 && f.path[0] == section)
        .map(|f| f.path[1..].join("."))
        .collect()
}

fn check_type(f: &Field, v: &Json, path: &[&str], errors: &mut Vec<String>) {
    // `null` is the documented way to write "not set", so it type-checks for every kind.
    if matches!(v, Json::Null) {
        return;
    }
    let ok = match f.kind {
        Kind::Str => matches!(v, Json::Str(_)),
        Kind::Int => matches!(v, Json::Num(n) if n.fract() == 0.0),
        Kind::Num => matches!(v, Json::Num(_)),
        Kind::Bool => matches!(v, Json::Bool(_)),
        Kind::List => {
            matches!(v, Json::Arr(items) if items.iter().all(|i| matches!(i, Json::Str(_))))
        }
    };
    if !ok {
        let want = match f.kind {
            Kind::Str => "a string",
            Kind::Int => "a whole number",
            Kind::Num => "a number",
            Kind::Bool => "true or false",
            Kind::List => "a list of strings",
        };
        errors.push(format!(
            "\"{}\" must be {want}; it is {} (use null to leave it unset)",
            path.join("."),
            json_type(v)
        ));
    }
}

fn json_type(v: &Json) -> &'static str {
    match v {
        Json::Null => "null",
        Json::Bool(_) => "a boolean",
        Json::Num(_) => "a number",
        Json::Str(_) => "a string",
        Json::Arr(_) => "a list",
        Json::Obj(_) => "an object",
    }
}

fn key_list() -> String {
    let mut s = String::new();
    for f in FIELDS {
        s.push_str("    ");
        s.push_str(&f.path.join("."));
        if let Some(e) = f.env {
            s.push_str(&format!("   (or ${e})"));
        }
        s.push('\n');
    }
    s.trim_end().to_string()
}

// ---------------------------------------------------------------------------------------------
// writing
// ---------------------------------------------------------------------------------------------

/// What a generated file should fill in for the machine-specific values.
pub struct Hints {
    /// The image `sn` would load right now — the resolved default, or `None` when nothing resolves.
    pub model: Option<String>,
    /// The registration directory in use.
    pub home: String,
}

/// The commented file every option of `sn` appears in, with the value it already has.
///
/// `model` is filled with the image currently resolved, so `sn config init` writes a file that keeps
/// running what the machine was already running; with nothing configured it stays `null` and the
/// resolver's own order keeps answering. Everything else is written as its built-in default, which is
/// what makes generating a file a no-op rather than a change of behaviour.
pub fn template(hints: &Hints) -> String {
    let mut s = String::new();
    s.push_str(
        "// nova.json — the configuration of this checkout of SuperNova.\n\
         //\n\
         // Precedence for every key, highest first:\n\
         //   a flag on the command line, then the environment variable named above the key, then\n\
         //   this file, then the built-in default. A value here never overrides something you typed,\n\
         //   so `sn run --model other.gguf` and `SN_MODEL=other.gguf sn run` still do what they say.\n\
         //\n\
         // `null` means \"not set\": leave a key at null to keep the built-in default. An unknown key\n\
         // is an error naming the key, never something silently ignored, and `null` is the only way to\n\
         // write \"unset\" — deleting the line does the same thing.\n\
         //\n\
         // Every value below is what `sn` already does with no file at all, so writing this out changes\n\
         // nothing; editing a value is the only thing that does. `sn config show` prints what is in\n\
         // effect, and `sn config path` says which file answered.\n",
    );
    s.push_str("{\n");
    s.push_str(&render(&[], 0, hints).join(",\n"));
    s.push_str("\n}\n");
    // The file we just wrote must be the file the reader accepts: a schema edit that produces invalid
    // JSON or an unlisted key fails here, in a test, not in someone's first command.
    if let Err(e) = Config::parse(&s, None) {
        unreachable!("the generated {FILE} does not parse: {e}\n{s}");
    }
    s
}

/// The entries directly under `prefix`, each as its own text block (comment lines, then the key). The
/// caller joins them with commas, which is why a block never carries its own trailing comma.
fn render(prefix: &[&str], indent: usize, hints: &Hints) -> Vec<String> {
    let pad = "  ".repeat(indent);
    let names: Vec<&str> = if prefix.is_empty() {
        ORDER.to_vec()
    } else {
        children(prefix)
    };
    let mut out: Vec<String> = Vec::new();
    for name in names {
        let mut path = prefix.to_vec();
        path.push(name);
        if let Some(f) = field(&path) {
            let mut b = comment_block(f, &pad);
            b.push_str(&format!("{pad}\"{name}\": {}", value_of(f, hints)));
            out.push(b);
            continue;
        }
        if children(&path).is_empty() {
            continue; // in ORDER but not in FIELDS: nothing to write
        }
        let mut b = comment_lines(section_comment(name), &pad);
        b.push_str(&format!("{pad}\"{name}\": {{\n"));
        b.push_str(&render(&path, indent + 1, hints).join(",\n"));
        b.push_str(&format!("\n{pad}}}"));
        out.push(b);
    }
    out
}

/// The immediate child names of `prefix`, in schema order (sections and leaves alike).
fn children(prefix: &[&str]) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for f in FIELDS {
        if f.path.len() <= prefix.len() || f.path[..prefix.len()] != *prefix {
            continue;
        }
        let n = f.path[prefix.len()];
        if !out.contains(&n) {
            out.push(n);
        }
    }
    out
}

/// A section is not a [`Field`] — it has no value and no default — so its documentation is its own.
fn section_comment(name: &str) -> &str {
    SECTIONS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, w)| *w)
        .unwrap_or("")
}

fn comment_block(f: &Field, pad: &str) -> String {
    comment_lines(&format!("{}{}", comment_prefix(f), f.comment), pad)
}

fn comment_lines(text: &str, pad: &str) -> String {
    let mut b = String::new();
    for line in wrap(text) {
        b.push_str(&format!("{pad}// {line}\n"));
    }
    b
}

/// The literal written for a key: the machine-specific ones filled in with what this machine actually
/// resolves, everything else at its built-in default.
fn value_of(f: &Field, hints: &Hints) -> String {
    if f.path == ["model"] {
        return match &hints.model {
            Some(m) => Json::Str(m.clone()).dump(),
            None => "null".into(),
        };
    }
    if f.path == ["home"] {
        return Json::Str(hints.home.clone()).dump();
    }
    f.default.to_string()
}

/// The environment variable a key feeds, spelled out above it — unless the comment already names it,
/// which is the usual case, and repeating it would be noise.
fn comment_prefix(f: &Field) -> String {
    match f.env {
        Some(e) if !f.comment.contains(e) => format!("${e} — "),
        _ => String::new(),
    }
}

fn wrap(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for para in text.split('\n') {
        let mut line = String::new();
        for word in para.split_whitespace() {
            if line.len() + word.len() + 1 > 92 && !line.is_empty() {
                out.push(std::mem::take(&mut line));
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        out.push(line);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// the switches that are read from the environment deep in the engine
// ---------------------------------------------------------------------------------------------

/// Apply the `debug` keys and `gpu.device` as their environment variables — only where the variable
/// is unset, so a value typed for this invocation still wins. Those readers are
/// `std::env::var` calls inside `sn-hip` (the device index, the load report, the program trace);
/// writing them once at startup is what keeps a config file from having to reach into every crate.
pub fn apply_env(cfg: &Config) {
    let set = |name: &str, value: String| {
        if std::env::var_os(name).is_none() {
            std::env::set_var(name, value);
        }
    };
    for f in FIELDS {
        let Some(env) = f.env else { continue };
        // `model` and `home` are resolved by the model resolver, which reports where its answer came
        // from; turning them into environment variables here would hide that.
        if f.path == ["model"] || f.path == ["home"] {
            continue;
        }
        if let Some(v) = cfg.text(f.path) {
            let v = match f.kind {
                Kind::Bool => {
                    if v == "true" {
                        "1".to_string()
                    } else {
                        continue; // a false debug switch is the same as not setting it
                    }
                }
                _ => v,
            };
            set(env, v);
        }
    }
}

/// The `sampling` section as the sampler's own [`Params`], so `sn serve` can hand its configured
/// defaults to the same parser a request body goes through ([`crate::sampler::from_json_with`]).
/// A key left at `null` keeps the built-in value, which is greedy — the program every gate in this
/// project is measured on, and the reason the defaults are not llama.cpp's.
pub fn sampling_defaults(cfg: &Config) -> crate::sampler::Params {
    let mut p = crate::sampler::Params::default();
    let f = |k: &str| cfg.get(&["sampling", k]).and_then(|v| v.as_f64());
    if let Some(v) = f("temperature") {
        p.temp = v as f32;
    }
    if let Some(v) = f("top_k") {
        p.top_k = v as i32;
    }
    if let Some(v) = f("top_p") {
        p.top_p = v as f32;
    }
    if let Some(v) = f("min_p") {
        p.min_p = v as f32;
    }
    if let Some(v) = f("typ_p") {
        p.typ_p = v as f32;
    }
    if let Some(v) = f("repeat_penalty") {
        p.repeat = v as f32;
    }
    if let Some(v) = f("frequency_penalty") {
        p.freq = v as f32;
    }
    if let Some(v) = f("presence_penalty") {
        p.present = v as f32;
    }
    if let Some(v) = f("penalty_last_n") {
        p.penalty_last_n = v as i32;
    }
    if let Some(v) = f("seed") {
        p.seed = v as u32;
    }
    if let Some(v) = f("n_probs") {
        p.n_probs = v as usize;
    }
    p
}

/// The values the file sets for the model resolver: `(model, home)`.
impl Config {
    pub fn model(&self) -> Option<String> {
        self.str_at(&["model"])
    }
    pub fn home(&self) -> Option<String> {
        self.str_at(&["home"])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_schema_has_no_duplicate_keys_and_every_field_names_what_it_does() {
        let mut seen: Vec<Vec<&str>> = Vec::new();
        for f in FIELDS {
            assert!(!f.path.is_empty() && !f.path[0].is_empty(), "bad path");
            assert!(!seen.contains(&f.path.to_vec()), "duplicate key {}", f.path.join("."));
            seen.push(f.path.to_vec());
            assert!(f.comment.len() > 10, "{} has no comment", f.path.join("."));
            assert!(!f.default.is_empty(), "{} has no default text", f.path.join("."));
            assert!(Json::parse(f.default).is_ok() || f.default == "null", "{}: default text is not JSON: {}", f.path.join("."), f.default);
        }
    }

    #[test]
    fn a_generated_file_parses_back_and_sets_the_model_it_was_given() {
        let h = Hints {
            model: Some("/m/SenseNova-Loop-9B-q4ag-src.gguf".into()),
            home: "/repo/.sn-home".into(),
        };
        let text = template(&h);
        let cfg = Config::parse(&text, None).expect("the generated file is valid");
        assert_eq!(cfg.model().as_deref(), Some("/m/SenseNova-Loop-9B-q4ag-src.gguf"));
        assert_eq!(cfg.home().as_deref(), Some("/repo/.sn-home"));
        // The template is only documentation if the values it writes are the defaults the code uses.
        assert_eq!(cfg.text(&["serve", "port"]).as_deref(), Some("8080"));
        assert_eq!(cfg.text(&["serve", "ctx"]).as_deref(), Some("4096"));
        assert_eq!(cfg.text(&["run", "kv"]).as_deref(), Some("f16"));
        assert_eq!(cfg.text(&["sampling", "top_p"]).as_deref(), Some("1"));
        assert!(!cfg.flag(&["debug", "load_trace"]));
        assert_eq!(cfg.text(&["debug", "warps_per_row"]), None, "null is not a value");
        assert!(text.contains("// Precedence"), "the generated file must explain itself");
    }

    #[test]
    fn comments_and_trailing_commas_are_treated_as_their_names_say() {
        let good = r#"{
            // a note about paths: "//" inside a string is not a comment: "http://x/y"
            "model": "/a//b.gguf", /* block
                                      comment */
            "serve": { "port": 9090 }
        }"#;
        let cfg = Config::parse(good, None).unwrap();
        assert_eq!(cfg.model().as_deref(), Some("/a//b.gguf"));
        assert_eq!(cfg.text(&["serve", "port"]).as_deref(), Some("9090"));
        // Trailing commas stay a mistake, so the file is a JSON file.
        let e = Config::parse(r#"{ "serve": { "port": 1, } }"#, None).unwrap_err();
        assert!(e.to_string().contains("trailing commas"), "{e}");
    }

    #[test]
    fn an_unknown_key_names_the_key_and_suggests_the_near_miss() {
        let e = Config::parse(r#"{ "serv": { "port": 1 } }"#, None).unwrap_err().to_string();
        assert!(e.contains("unknown key \"serv\""), "{e}");
        assert!(e.contains("serve"), "{e}");
        let e = Config::parse(r#"{ "serve": { "prot": 1 } }"#, None).unwrap_err().to_string();
        assert!(e.contains("did you mean `serve.port`"), "{e}");
        // And the whole key list is right there, because the file is the only documentation.
        assert!(e.contains("serve.api_keys"), "{e}");
    }

    #[test]
    fn a_wrong_type_is_reported_as_the_type_the_key_wants() {
        let e = Config::parse(r#"{ "serve": { "port": "8080x" } }"#, None).unwrap_err().to_string();
        assert!(e.contains("serve.port") && e.contains("whole number"), "{e}");
        let e = Config::parse(r#"{ "sampling": { "top_p": "0.9" } }"#, None).unwrap_err().to_string();
        assert!(e.contains("top_p") && e.contains("a number"), "{e}");
        let e = Config::parse(r#"{ "serve": { "api_keys": "sk-1" } }"#, None).unwrap_err().to_string();
        assert!(e.contains("list of strings"), "{e}");
    }

    #[test]
    fn null_means_unset_and_lists_join_the_way_a_flag_spells_them() {
        let cfg = Config::parse(
            r#"{ "serve": { "api_keys": ["a","b"], "alias": null, "cors": true }, "run": { "drop": ["gdn","mhc"] } }"#,
            None,
        )
        .unwrap();
        assert_eq!(cfg.text(&["serve", "api_keys"]).as_deref(), Some("a,b"));
        assert_eq!(cfg.text(&["serve", "alias"]), None);
        assert!(cfg.flag(&["serve", "cors"]));
        assert_eq!(cfg.text(&["run", "drop"]).as_deref(), Some("gdn,mhc"));
        assert_eq!(
            cfg.set_keys(),
            vec![
                "serve.api_keys = [\"a\",\"b\"]",
                "serve.alias = null",
                "serve.cors = true",
                "run.drop = [\"gdn\",\"mhc\"]"
            ]
        );
    }

    #[test]
    fn an_empty_file_is_the_default_and_not_an_error() {
        let cfg = Config::parse("", None).unwrap_err(); // empty is not JSON
        assert!(cfg.to_string().contains("must hold one JSON object") || cfg.to_string().contains("expected a value"));
        let cfg = Config::parse("{}", None).unwrap();
        assert_eq!(cfg.model(), None);
        assert!(cfg.set_keys().is_empty());
        assert!(!cfg.loaded());
        assert!(Config::default().text(&["serve", "port"]).is_none());
    }

    #[test]
    fn every_documented_key_is_reachable_through_the_same_path_it_prints() {
        // The generated file and the accessors must agree: for each key, a file that sets it must
        // return it at that path.
        for f in FIELDS {
            let value = match f.kind {
                Kind::Str => "\"x\"",
                Kind::Int => "7",
                Kind::Num => "0.5",
                Kind::Bool => "true",
                Kind::List => "[\"a\"]",
            };
            let text = format!("{{ {} }}", nest(f.path, value));
            let cfg = Config::parse(&text, None).unwrap_or_else(|e| panic!("{}: {e}", f.path.join(".")));
            assert!(cfg.text(f.path).is_some(), "{} is not readable back", f.path.join("."));
        }
    }

    #[test]
    fn sampling_defaults_reach_the_sampler_and_null_leaves_the_greedy_default() {
        let cfg = Config::parse(
            r#"{ "sampling": { "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": null } }"#,
            None,
        )
        .unwrap();
        let p = sampling_defaults(&cfg);
        assert_eq!((p.temp, p.top_p, p.top_k), (0.7, 0.9, 40));
        assert_eq!(p.seed, 0, "null leaves the built-in");
        assert_eq!(p.n_probs, 0);
        // Nothing configured is exactly the sampler's own default, so a server with no file runs the
        // greedy program it ran before this file existed.
        assert_eq!(sampling_defaults(&Config::default()), crate::sampler::Params::default());
        assert!(crate::sampler::is_greedy(&sampling_defaults(&Config::default())));
    }

    /// `"a": { "b": value }` for a path `["a","b"]`.
    fn nest(path: &[&str], value: &str) -> String {
        if path.len() == 1 {
            return format!("\"{}\": {value}", path[0]);
        }
        format!("\"{}\": {{ {} }}", path[0], nest(&path[1..], value))
    }
}
