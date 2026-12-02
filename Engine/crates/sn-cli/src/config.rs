//! `sn config` — the `nova.json` half of the command line: create it, print what is in effect, and
//! say which file answered (`sn-core::config` owns the file itself).
//!
//! Three commands, because there are exactly three questions about a config file:
//!
//! ```text
//!   sn config init [--out F] [--force]   write one with every option `sn` has, commented
//!   sn config show [--all]               which file is in effect, and what it changes
//!   sn config path                       the file a command would read (empty if none)
//! ```
//!
//! `init` is not a starting point, it is a *description of the present*: every value is written as
//! the default the binary already has, and `model` as the image this machine resolves right now, so
//! generating a file cannot change what the next command loads. That is deliberate — a generated
//! config that also changed behaviour would make the first `sn run` after it unexplainable.

use std::sync::OnceLock;

use sn_core::config::{self, Config, Hints};
use sn_core::error::{Error, Result};
use sn_core::paths;

/// Loaded once per process. `run()` in `main.rs` loads it before dispatching, so a config file that
/// does not parse is one clear error naming the file, rather than a different symptom in each
/// command that happens to read a key.
static PROCESS: OnceLock<Config> = OnceLock::new();

/// The config in effect for this process, loading it if that has not happened yet.
pub fn load() -> Result<Config> {
    if let Some(c) = PROCESS.get() {
        return Ok(c.clone());
    }
    let c = Config::load()?;
    let _ = PROCESS.set(c.clone());
    Ok(c)
}

/// The config, or an empty one. Every command calls this through `load()` at startup, so the empty
/// case is the no-file case, not a forgotten load.
pub fn get() -> Config {
    PROCESS.get().cloned().unwrap_or_default()
}

/// `sn config …`
pub fn cmd_config(
    positional: &[String],
    opt_val: &dyn Fn(&str) -> Option<String>,
    flag: &dyn Fn(&str) -> bool,
) -> Result<String> {
    match positional.get(1).map(|s| s.as_str()) {
        Some("init") | Some("new") | Some("write") => cmd_init(opt_val, flag),
        Some("path") => Ok(match Config::find()? {
            Some(p) => format!("{}\n", p.display()),
            None => String::new(),
        }),
        Some("show") => cmd_show(flag("--all")),
        _ => Ok("\
sn config init [--out <path>] [--force]   write a nova.json with every option sn has, commented
sn config show [--all]                    the file in effect and the values it sets
sn config path                            the file a command would read (nothing if there is none)
"
            .into()),
    }
}

/// Write the file. `--out` chooses the path; otherwise the repository's own `nova.json` (the one
/// every command finds from anywhere inside the tree), or the working directory if this is not a
/// SuperNova checkout.
fn cmd_init(opt_val: &dyn Fn(&str) -> Option<String>, flag: &dyn Fn(&str) -> bool) -> Result<String> {
    let cfg = load()?;
    let path = match opt_val("--out") {
        Some(p) => std::path::PathBuf::from(p),
        None => match paths::repo_root() {
            Some(root) => root.join(config::FILE),
            None => std::path::PathBuf::from(config::FILE),
        },
    };
    if path.exists() && !flag("--force") {
        return Err(Error::msg(format!(
            "{} already exists. Edit it, or pass --force to rewrite it (which throws away your edits \
             and re-pins `model` to whatever resolves now).",
            path.display()
        )));
    }
    // Fill in the two machine-specific keys with what this machine actually resolves, so the file
    // repeats the present instead of inventing one.
    let model = paths::resolve_model(None, cfg.model().as_deref()).ok().map(|r| r.path.to_string_lossy().into_owned());
    let home = paths::sn_home().to_string_lossy().into_owned();
    let text = config::template(&Hints { model: model.clone(), home: home.clone() });
    std::fs::write(&path, &text).map_err(|e| Error::msg(format!("{}: {e}", path.display())))?;
    Ok(format!(
        "{} ({} lines): every option sn has, at the value it already has.\n\
         model = {}\n\
         home  = {}\n\
         change the model line to change what a bare `sn` loads; precedence is a flag, then\n\
         $SN_MODEL, then this file, then the built-in default.\n",
        path.display(),
        text.lines().count(),
        match &model {
            Some(m) => m.clone(),
            None => "null (nothing resolves on this machine yet — run Tools/install-models.sh)".into(),
        },
        home
    ))
}

/// Print what is in effect: the file, the home directory and the model (each with the rule that
/// answered), then the keys the file sets. `--all` lists every key `sn` reads.
fn cmd_show(all: bool) -> Result<String> {
    let cfg = load()?;
    let mut s = String::new();
    match cfg.path() {
        Some(p) => {
            s.push_str(&format!("config      : {}\n", p.display()));
            let set = cfg.set_keys();
            s.push_str(&format!("  keys set   : {}\n", set.len()));
            for k in set {
                s.push_str(&format!("    {k}\n"));
            }
        }
        None => s.push_str("config      : none (every value below is the built-in default)\n"),
    }
    let (home, home_src) = paths::sn_home_with_source();
    s.push_str(&format!("home        : {}  [from {}]\n", home.display(), home_src.label()));
    s.push_str(&format!("default link : {}\n", paths::default_model_link().display()));
    match paths::resolve_model(None, cfg.model().as_deref()) {
        Ok(r) => s.push_str(&format!("model       : {}  [from {}]\n", r.path.display(), r.source.label())),
        Err(e) => s.push_str(&format!("model       : {}\n", e.to_string().trim())),
    }
    if all {
        s.push_str("\nevery key sn reads (value = the one in effect; `default` = not set anywhere):\n");
        for f in config::FIELDS {
            let value = match cfg.text(f.path) {
                Some(v) => format!("{v}   [from {}]", cfg.path().map(|p| p.display().to_string()).unwrap_or_else(|| "?".into())),
                None => match f.env.and_then(|e| std::env::var(e).ok().map(|v| (e, v))) {
                    Some((env_name, v)) => format!("{v}   [from ${env_name}]"),
                    None => format!("{}   (built-in default)", f.default),
                },
            };
            s.push_str(&format!("  {:<28} {value}\n", f.path.join(".")));
        }
    } else {
        s.push_str("\nsn config show --all lists every key sn reads, with the value in effect.\n");
    }
    Ok(s)
}
