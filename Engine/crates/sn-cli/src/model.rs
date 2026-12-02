//! Which image a command loads when it does not name one, and what it says about that image when it
//! prints a banner (`Docs/custom-quant-plan.md` §5.1).
//!
//! There was no default to change: every command required `--model`, so "make it the default" is a
//! new mechanism, not a changed string. The order lives in `sn_core::paths` (`--model` →
//! `$SN_MODEL` → `$SN_HOME/models/default`, where the last one is a symlink, so rollback is one
//! `ln -sfn` and `sn` stays free of a registry). This file is the CLI half: one entry point every
//! command calls, and the banner line that makes a default changing underneath someone visible —
//! the resolved path, where it came from, and the image's element-type census.

use sn_core::error::{Error, Result};
use sn_core::gguf::{census_line, Gguf};
use sn_core::paths::{self, ModelSource, ResolvedModel};

/// The image to open: a path, and the rule that chose it.
pub struct Chosen {
    pub path: String,
    pub source: ModelSource,
}

impl Chosen {
    pub fn open(&self) -> Result<Gguf> {
        Gguf::open(&self.path).map_err(|e| Error::msg(format!("{}: {e}", self.path)))
    }

    /// One banner line, in every command that prints a banner. An explicitly named model prints its
    /// path alone; anything inherited from the environment or from the default says so, and the
    /// census (`210 × q4_ag128, 280 × f32`) rides with it, because that is the difference between
    /// two images that otherwise have almost the same name.
    pub fn banner(&self, g: &Gguf) -> String {
        let from = match self.source {
            ModelSource::Cli => String::new(),
            s => format!("  [from {}]", s.label()),
        };
        format!("model: {}{from}  weights: {}", self.path, census_line(&g.census()))
    }
}

/// Resolve the model for a command. `positional` is the command's positional argument, if it takes
/// one; it is tried *before* `$SN_MODEL`, because every existing invocation spells its model out and
/// none of them may start loading something else because of a variable in the environment.
pub fn choose(
    opt_val: &dyn Fn(&str) -> Option<String>,
    positional: Option<String>,
    usage: &str,
) -> Result<Chosen> {
    let named = opt_val("--model")
        .or_else(|| opt_val("-m"))
        .or_else(|| positional.filter(|p| !p.trim().is_empty()));
    resolve(named.as_deref()).map_err(|e| Error::msg(format!("{e}\n  usage: {usage}")))
}

/// `--model`/`$SN_MODEL`/`nova.json`'s `model`/the default link, in that order. A name from
/// `paths::KNOWN_MODELS` is accepted where a path is expected, so `SN_MODEL=q4ag-src` works as well
/// as a path. The config value is read from the file `sn config path` names — which is why a bare
/// `sn run` and `sn config show` can never disagree about which image is meant.
pub fn resolve(named: Option<&str>) -> Result<Chosen> {
    let cfg = crate::config::get();
    let ResolvedModel { path, source } = paths::resolve_model(named, cfg.model().as_deref())?;
    Ok(Chosen { path: path.to_string_lossy().into_owned(), source })
}

/// The default image if one is configured, otherwise `None`. For the places where a model is
/// optional (a chat template that can be forced on the command line), so that not having a default
/// stays the non-error it is today.
pub fn implicit() -> Option<String> {
    paths::resolve_model(None, crate::config::get().model().as_deref())
        .ok()
        .map(|r| r.path.to_string_lossy().into_owned())
}

/// `sn model`: the path the rest of the tools should use. A shell or python script that has no
/// `--model` of its own asks this instead of repeating the resolution order — which is why the order
/// exists in exactly one place.
pub fn cmd_model(opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let named = opt_val("--model").or_else(|| opt_val("-m"));
    let c = resolve(named.as_deref())?;
    if opt_val("--json").is_none() {
        return Ok(format!("{}\n", c.path));
    }
    let g = c.open()?;
    let mut j = crate::Json::new();
    j.begin(None, "{");
    j.field("path", crate::json_str(&c.path));
    j.field("source", crate::json_str(c.source.label()));
    j.field("file_type", crate::json_str(&g.file_type_name()));
    j.begin(Some("census"), "[");
    for r in g.census() {
        j.begin(None, "{");
        j.field("type", crate::json_str(&r.type_name));
        j.field_num("type_id", r.type_id);
        j.field_num("tensors", r.n_tensors);
        j.field_num("bytes", r.bytes);
        j.end("}");
    }
    j.end("]");
    j.end("}");
    Ok(j.finish())
}
