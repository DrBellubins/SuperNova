//! Finding the repository's non-code assets from a process whose working directory is unknown.
//!
//! The cargo workspace lives in `Engine/`, while the frozen golden corpus (`Docs/golden/`) and the
//! helper scripts (`Tools/`) live at the repository root, and `Tools/build-kernels.sh` writes its
//! kernel images into `Engine/target/hip/`. So the two directories a command is plausibly run from
//! are the repo root (`Engine/target/release/sn`, `Tools/ask.sh`) and `Engine/` (`cargo test`).
//! A default path like `Docs/golden/expected.tsv` or `target/hip` cannot be resolved against the
//! working directory alone, and getting it wrong fails silently: no images registered, no expected
//! rows read.
//!
//! Every *default* resource path therefore goes through [`resolve_file`] / [`resolve_dir`]: the path
//! is tried as given first (an explicit path from the command line is never rewritten), then against
//! each ancestor of the working directory, then against each ancestor of the running executable's
//! directory. The first candidate that exists wins. A path handed in by the caller is used verbatim.

use std::path::{Path, PathBuf};

/// Directories to try, in order: the working directory and its ancestors, then the directory of the
/// running executable and its ancestors. Deduplicated by string, deepest first, so the closest hit
/// wins. `current_exe()` failing (no permission, exotic platform) only costs the second half.
fn roots() -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let mut out: Vec<PathBuf> = Vec::new();
    for start in [std::env::current_dir().ok(), exe_dir] {
        let Some(mut p) = start else { continue };
        loop {
            if !out.iter().any(|q| q == &p) {
                out.push(p.clone());
            }
            if !p.pop() {
                break;
            }
        }
    }
    out
}

fn resolve(rel: &str, want_dir: bool) -> Option<PathBuf> {
    let rel = rel.trim();
    if rel.is_empty() {
        return None;
    }
    let hit = |p: &std::path::Path| {
        if want_dir {
            p.is_dir()
        } else {
            p.is_file()
        }
    };
    for root in roots() {
        // `root.join(rel)` keeps `rel` verbatim when it is absolute, which is why an explicit path
        // from the command line resolves on the first iteration and is never rewritten.
        let p = root.join(rel);
        if hit(&p) {
            return Some(p);
        }
    }
    None
}

/// The first existing *file* at `rel`, searched over [`roots`]. `None` means "not in this tree".
pub fn resolve_file(rel: &str) -> Option<PathBuf> {
    resolve(rel, false)
}

/// The first existing *directory* at `rel`, searched over [`roots`].
pub fn resolve_dir(rel: &str) -> Option<PathBuf> {
    resolve(rel, true)
}

/// The repository root: the nearest ancestor of the working directory or of the running executable
/// that is a SuperNova checkout — it has `Engine/Cargo.toml` under it. Where [`resolve_file`] answers
/// "where is this asset", this answers "which tree am I in", and is what anchors a file that is
/// meant to be *at* the root (`nova.json`) rather than merely inside the tree.
pub fn repo_root() -> Option<PathBuf> {
    roots().into_iter().find(|r| r.join("Engine/Cargo.toml").is_file())
}

// ---------------------------------------------------------------------------------------------
// Which model an invocation loads when it does not name one (`Docs/custom-quant-plan.md` §5.1).
//
// `sn` had no default: every command required `--model`, and there was nothing to change when a new
// image became the one to ship. "The default" is therefore a *resolution order*, and the middle of it
// is a symlink (`<home>/models/default`), which keeps the engine free of a registry and makes
// rollback one `ln -sfn`. An explicit path is still never rewritten — but a name (`q4_k_m`) is
// accepted too, so `SN_MODEL=q4_k_m` is a shorter rollback than typing a path.
//
// ```text
//   --model <path|name>   →   $SN_MODEL   →   nova.json "model"   →   <home>/models/default
// ```
//
// `home`, the directory those symlinks live in, has an order of its own: `$SN_HOME`, then
// `nova.json`'s `home` key, then the repository's own `.sn-home` (found by the same ancestor search
// as every other default asset, which is what keeps a checkout self-contained: nothing outside the
// tree has to exist for it to run), then `~/.local/share/sensenova` for a machine that keeps its
// models in the usual place. Every answer is printed with its source: a default that changed
// underneath someone is the failure mode to make visible (§5.1).
// ---------------------------------------------------------------------------------------------

/// Overrides the resolved model, exactly as `--model` does.
pub const MODEL_ENV: &str = "SN_MODEL";
/// Where `models/default` lives.
pub const HOME_ENV: &str = "SN_HOME";
/// The repository-local home directory, used when `$SN_HOME` and `nova.json` name neither.
pub const REPO_HOME: &str = ".sn-home";
/// A directory to look for the images named in [`KNOWN_MODELS`] when they are not registered under
/// `$SN_HOME/models`. One line in a shell profile points it at a checkout of the model files.
pub const MODEL_DIR_ENV: &str = "SN_MODEL_DIR";

/// An image this project can name. `file` is the basename it is recognised by; `hints` are
/// repository-relative directories it is built into, searched through [`roots`] like every other
/// default asset, so a fresh checkout can say where each image is (or is not) without a registry.
pub struct KnownModel {
    pub alias: &'static str,
    pub what: &'static str,
    pub file: &'static str,
    pub hints: &'static [&'static str],
}

pub const KNOWN_MODELS: &[KnownModel] = &[
    KnownModel {
        alias: "q4_k_m",
        what: "the Q4_K_M release — the reference every gate is measured against",
        file: "SenseNova-Loop-9B-Q4_K_M.gguf",
        hints: &[],
    },
    KnownModel {
        alias: "q4ag-src",
        what: "source-native q4_ag128 (fastest; quality gate G3 is red — custom-quant-plan §10)",
        file: "SenseNova-Loop-9B-q4ag-src.gguf",
        hints: &["Engine/target/q4ag-src", "Engine/target"],
    },
    KnownModel {
        alias: "q4ag-double",
        what: "q4_ag128 requant of the release (a double quantisation, kept for comparison)",
        file: "SenseNova-Loop-9B-q4ag.gguf",
        hints: &["Engine/target/q4ag", "Engine/target"],
    },
];

/// Where a model path came from. Printed in every banner: a default that changes underneath someone
/// is the failure mode to make visible (§5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelSource {
    Cli,
    /// `--model q4_k_m`: a name from [`KNOWN_MODELS`], not a path.
    CliName,
    Env,
    EnvName,
    /// The `model` key of the `nova.json` this command read.
    Config,
    /// `<home>/models/default`.
    DefaultLink,
}

impl ModelSource {
    pub fn label(&self) -> &'static str {
        match self {
            ModelSource::Cli => "--model",
            ModelSource::CliName => "--model (by name)",
            ModelSource::Env => "$SN_MODEL",
            ModelSource::EnvName => "$SN_MODEL (by name)",
            ModelSource::Config => "nova.json",
            ModelSource::DefaultLink => "models/default",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedModel {
    pub path: PathBuf,
    pub source: ModelSource,
}

/// `$SN_HOME`, or `~/.local/share/sensenova` when it is not set.
pub fn sn_home() -> PathBuf {
    sn_home_with_source().0
}

/// The same answer with the rule that gave it, for `sn info` and `sn config show`: the registration
/// directory is the one place a machine's configuration can disagree with itself, so a reader has to
/// be able to see which of the four sources answered.
pub fn sn_home_with_source() -> (PathBuf, HomeSource) {
    let env_home = non_empty(HOME_ENV);
    // A config that does not parse is reported by the command that loads it (`sn-cli`) before it gets
    // here; at this point its absence is the normal "no file" case, not a swallowed error.
    let cfg_home = crate::config::Config::load().ok().and_then(|c| c.home());
    let repo = resolve_dir(REPO_HOME);
    sn_home_with(
        env_home.as_deref(),
        cfg_home.as_deref(),
        repo,
        xdg_home(),
    )
}

/// The home order as a pure function: `$SN_HOME` → `nova.json`'s `home` → the repository's
/// `.sn-home` → the XDG directory. Tested with the sources injected, because a test that read this
/// machine's `$SN_HOME` would change its answer when the machine is configured.
pub fn sn_home_with(
    env_home: Option<&str>,
    cfg_home: Option<&str>,
    repo_home: Option<PathBuf>,
    fallback: PathBuf,
) -> (PathBuf, HomeSource) {
    if let Some(h) = env_home.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        return (expand_tilde(h), HomeSource::Env);
    }
    if let Some(h) = cfg_home.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        return (expand_tilde(h), HomeSource::Config);
    }
    if let Some(p) = repo_home {
        return (p, HomeSource::Repo);
    }
    (fallback, HomeSource::Xdg)
}

/// Where the registration directory came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeSource {
    Env,
    Config,
    /// The repository's own `.sn-home`.
    Repo,
    /// `~/.local/share/sensenova`.
    Xdg,
}

impl HomeSource {
    pub fn label(&self) -> &'static str {
        match self {
            HomeSource::Env => "$SN_HOME",
            HomeSource::Config => "nova.json",
            HomeSource::Repo => "repository .sn-home",
            HomeSource::Xdg => "~/.local/share/sensenova",
        }
    }
}

/// The XDG fallback, which is what a machine with nothing configured gets.
fn xdg_home() -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(".local/share/sensenova")
}

/// The directory images are registered in (`models/default` is a symlink into it).
pub fn model_dir() -> PathBuf {
    sn_home().join("models")
}

/// The default link itself. It is allowed not to exist — that is what "no default" means.
pub fn default_model_link() -> PathBuf {
    model_dir().join("default")
}

fn expand_tilde(s: &str) -> PathBuf {
    if let Some(rest) = s.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(s)
}

fn non_empty(name: &str) -> Option<String> {
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()).filter(|v| !v.trim().is_empty())
}

/// Directories an image named in [`KNOWN_MODELS`] may live in: the registration directory, then
/// `$SN_MODEL_DIR`, then the build directories under each ancestor of the cwd or the executable.
fn name_search_dirs() -> Vec<PathBuf> {
    let mut out = vec![model_dir()];
    if let Some(d) = non_empty(MODEL_DIR_ENV) {
        out.push(expand_tilde(&d));
    }
    for root in roots() {
        for k in KNOWN_MODELS {
            for h in k.hints {
                out.push(root.join(h));
            }
        }
    }
    out.iter().enumerate().map(|(i, p)| (i, p.clone())).filter(|(i, p)| !out[..*i].iter().any(|q| q == p)).map(|(_, p)| p).collect()
}

/// The names an alias may be registered under inside `$SN_HOME/models`: `Tools/install-models.sh`
/// links the bare alias, and a hand-made link may be spelled `<alias>.gguf`.
fn registered_names(alias: &str) -> [String; 2] {
    [alias.to_string(), format!("{alias}.gguf")]
}

/// Resolve one of [`KNOWN_MODELS`]' names to a file, or `None`: first what is registered under
/// `$SN_HOME/models`, then the release's own basename anywhere in [`name_search_dirs`].
pub fn find_model_name(name: &str) -> Option<PathBuf> {
    let k = KNOWN_MODELS.iter().find(|k| k.alias == name)?;
    let dirs = name_search_dirs();
    for n in registered_names(k.alias).iter() {
        for dir in &dirs {
            let p = dir.join(n);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for dir in dirs {
        let p = dir.join(k.file);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Every named image with where it was found (`None` = not found), for the error text and `sn info`.
pub fn known_models() -> Vec<(&'static KnownModel, Option<PathBuf>)> {
    let dirs = name_search_dirs();
    KNOWN_MODELS
        .iter()
        .map(|k| {
            let hit = registered_names(k.alias)
                .iter()
                .flat_map(|n| dirs.iter().map(move |d| d.join(n)))
                .chain(dirs.iter().map(|d| d.join(k.file)))
                .find(|p| p.is_file());
            (k, hit)
        })
        .collect()
}

/// A `~`-relative or absolute spec that is a file, if it is one.
fn spec_as_file(spec: &str, exists: &dyn Fn(&Path) -> bool) -> Option<PathBuf> {
    let p = expand_tilde(spec.trim());
    if exists(&p) {
        Some(p)
    } else {
        None
    }
}

/// The order itself, with the filesystem and the name table injected so the precedence is testable:
/// explicit (`--model`) → `$SN_MODEL` → `nova.json`'s `model` → `<home>/models/default`. Each spec
/// is tried as a path and then as a name. A `$SN_MODEL` that is set but does not exist is an error
/// rather than a quiet fall-through to the default — an override that does nothing is the worst kind
/// of silent change, and a config file that names a moved file is the same mistake made persistent.
///
/// Returns the chosen path and source, or the list of candidates that were tried.
pub fn choose_model(
    cli: Option<&str>,
    env_model: Option<&str>,
    cfg_model: Option<&str>,
    default_link: &Path,
    by_name: &dyn Fn(&str) -> Option<PathBuf>,
    exists: &dyn Fn(&Path) -> bool,
) -> std::result::Result<ResolvedModel, Vec<String>> {
    let mut tried: Vec<String> = Vec::new();
    for (spec, path_src, name_src) in [
        (cli, ModelSource::Cli, ModelSource::CliName),
        (env_model, ModelSource::Env, ModelSource::EnvName),
        (cfg_model, ModelSource::Config, ModelSource::Config),
    ] {
        let Some(spec) = spec.map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            if spec.is_some() {
                tried.push(format!("{} = set but empty", path_src.label()));
            } else {
                tried.push(format!("{} not given", path_src.label()));
            }
            continue;
        };
        if let Some(p) = spec_as_file(spec, exists) {
            return Ok(ResolvedModel { path: p, source: path_src });
        }
        if let Some(p) = by_name(spec) {
            return Ok(ResolvedModel { path: p, source: name_src });
        }
        tried.push(format!("{} = {spec} (no such file, and not a known image name)", path_src.label()));
    }
    if cli.map(|s| !s.trim().is_empty()).unwrap_or(false)
        || env_model.map(|s| !s.trim().is_empty()).unwrap_or(false)
        || cfg_model.map(|s| !s.trim().is_empty()).unwrap_or(false)
    {
        // An override was named and nothing matched it: say so instead of loading a different model.
        tried.push(format!("{} = {} (not consulted: an override was named)", ModelSource::DefaultLink.label(), default_link.display()));
        return Err(tried);
    }
    tried.push(format!("{} = {} ({})", ModelSource::DefaultLink.label(), default_link.display(), if exists(default_link) { "exists" } else { "does not exist" }));
    if exists(default_link) {
        return Ok(ResolvedModel { path: default_link.to_path_buf(), source: ModelSource::DefaultLink });
    }
    Err(tried)
}

/// The error every command shows when nothing resolves: each candidate searched, every image this
/// project knows and where it is, and the one `ln -sfn` that would configure a default. A fresh
/// checkout should be able to read this and know what to do, which is why it is built from the
/// search state rather than from a generic "model not found".
pub fn model_not_found_message(named: Option<&str>, tried: &[String]) -> String {
    let head = match named.map(|s| s.trim()).filter(|s| !s.is_empty()) {
        Some(spec) => format!("nothing matches the model {spec:?} (it is not a readable file and not a name below).\n"),
        None => String::from("no model was named, and no default is configured.\n"),
    };
    let mut s = head;
    for t in tried {
        s.push_str("  tried: ");
        s.push_str(t);
        s.push('\n');
    }
    s.push_str("  images this project knows by name:\n");
    for (k, hit) in known_models() {
        match hit {
            Some(p) => s.push_str(&format!("    {:<13} {}  [{}]\n", k.alias, k.what, p.display())),
            None => s.push_str(&format!("    {:<13} {}  [not found]\n", k.alias, k.what)),
        }
    }
    s.push_str(&format!(
        "  to set a default: Tools/install-models.sh --default <alias>, or a \"model\" key in \"{}\".\n\
         \x20 A by-hand default is: mkdir -p {} && ln -sfn <image.gguf> {}",
        crate::config::FILE,
        model_dir().display(),
        default_model_link().display()
    ));
    s
}

/// Resolve the model to load: `--model <path|name>` → `$SN_MODEL` → `nova.json` → the default link.
/// The error names every candidate searched and every image this project knows about (§5.1: a fresh
/// checkout must be self-explaining). `cfg_model` is the `model` key of the config file this command
/// read, or `None`.
pub fn resolve_model(cli: Option<&str>, cfg_model: Option<&str>) -> crate::Result<ResolvedModel> {
    match choose_model(
        cli,
        non_empty(MODEL_ENV).as_deref(),
        cfg_model,
        &default_model_link(),
        &find_model_name,
        &|p: &Path| p.exists(),
    ) {
        // Report the file, not the symlink: `$SN_HOME/models/default` is how the choice was made
        // (and is printed as its source), but the banner should name the bytes that were opened.
        Ok(r) => Ok(ResolvedModel {
            path: std::fs::canonicalize(&r.path).unwrap_or(r.path),
            ..r
        }),
        Err(tried) => {
            // The head of the message names the spec the caller *did* give, whichever level it came
            // from: "no model was named" is the wrong sentence when nova.json named one that moved.
            let env_model = non_empty(MODEL_ENV);
            let named = cli.or(env_model.as_deref()).or(cfg_model);
            Err(crate::Error::msg(model_not_found_message(named, &tried)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_next_to_the_test_binary_resolves() {
        // Integration/unit tests run with the package directory as the working directory, so this
        // is the crate's own manifest.
        assert!(resolve_file("Cargo.toml").is_some());
    }

    #[test]
    fn ancestors_of_the_working_directory_are_searched() {
        // From `Engine/crates/sn-core` the workspace root is two levels up: the walk has to climb.
        let hit = resolve_dir("crates/sn-core").expect("the workspace root is an ancestor");
        assert!(hit.join("src/lib.rs").is_file() || hit.join("lib.rs").is_file());
    }

    #[test]
    fn missing_assets_report_none_instead_of_a_phantom_path() {
        assert!(resolve_file("Docs/golden/definitely-not-a-corpus.tsv").is_none());
        assert!(resolve_dir("no/such/directory").is_none());
        assert!(resolve_file("   ").is_none());
    }

    #[test]
    fn the_repository_root_is_found_from_inside_the_workspace() {
        // Tests run with the package directory as the cwd, so the root is three levels up. The test
        // asserts the *shape* of the answer, not this machine's paths: it must be the directory with
        // `Engine/Cargo.toml` in it, and it must be an ancestor of the manifest.
        let root = repo_root().expect("the tests run inside a SuperNova checkout");
        assert!(root.join("Engine/Cargo.toml").is_file());
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(manifest.starts_with(&root), "{root:?} is not an ancestor of {manifest:?}");
    }

    // ---- the default model (`Docs/custom-quant-plan.md` §5.1) -------------------------------

    /// A filesystem that is a set of paths, and a name table that is a map. `choose_model` takes
    /// them as arguments so the precedence is testable without touching the real `$SN_MODEL`.
    struct Fx { files: Vec<&'static str>, names: Vec<(&'static str, &'static str)> }
    impl Fx {
        fn exists(&self) -> impl Fn(&Path) -> bool + '_ {
            move |p: &Path| self.files.iter().any(|f| Path::new(f) == p)
        }
        fn by_name(&self) -> impl Fn(&str) -> Option<PathBuf> + '_ {
            move |n: &str| self.names.iter().find(|(a, _)| *a == n).map(|(_, p)| PathBuf::from(p))
        }
    }
    const DEFAULT: &str = "/home/sn/.local/share/sensenova/models/default";

    #[test]
    fn an_explicit_path_beats_the_env_and_the_default() {
        let fx = Fx { files: vec!["/a/explicit.gguf", "/env/model.gguf", DEFAULT], names: vec![] };
        let r = choose_model(Some("/a/explicit.gguf"), Some("/env/model.gguf"), None, Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap();
        assert_eq!((r.path.to_str().unwrap(), r.source), ("/a/explicit.gguf", ModelSource::Cli));
    }

    #[test]
    fn without_an_explicit_path_the_env_comes_before_the_default_link() {
        let fx = Fx { files: vec!["/env/model.gguf", DEFAULT], names: vec![] };
        let r = choose_model(None, Some("/env/model.gguf"), None, Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap();
        assert_eq!(r.source, ModelSource::Env);
        let r = choose_model(None, None, None, Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap();
        assert_eq!((r.path.to_str().unwrap(), r.source), (DEFAULT, ModelSource::DefaultLink));
    }

    #[test]
    fn an_image_name_is_accepted_where_a_path_is_expected() {
        let fx = Fx {
            files: vec!["/x/SenseNova-Loop-9B-Q4_K_M.gguf"],
            names: vec![("q4_k_m", "/x/SenseNova-Loop-9B-Q4_K_M.gguf")],
        };
        let r = choose_model(Some("q4_k_m"), None, None, Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap();
        assert_eq!((r.path.to_str().unwrap(), r.source), ("/x/SenseNova-Loop-9B-Q4_K_M.gguf", ModelSource::CliName));
        // A path is tried before a name, so a real file called `q4_k_m` is not shadowed by the table.
        let fx2 = Fx { files: vec!["q4_k_m"], names: fx.names.clone() };
        assert_eq!(choose_model(Some("q4_k_m"), None, None, Path::new(DEFAULT), &fx2.by_name(), &fx2.exists()).unwrap().source, ModelSource::Cli);
    }

    #[test]
    fn an_override_that_matches_nothing_does_not_silently_load_the_default() {
        let fx = Fx { files: vec![DEFAULT], names: vec![] };
        let e = choose_model(None, Some("/env/typo.gguf"), None, Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap_err();
        assert!(e.iter().any(|t| t.contains("$SN_MODEL") && t.contains("no such file")), "{e:?}");
        assert!(e.iter().any(|t| t.contains("not consulted")), "{e:?}");
    }

    #[test]
    fn the_config_file_is_an_override_so_the_default_link_is_not_consulted() {
        // `nova.json` naming an image that does not exist must be an error, not a quiet load of
        // whatever the default link happens to point at: the file is the machine's stated intent.
        let fx = Fx { files: vec!["/cfg/model.gguf", "/env/model.gguf", DEFAULT], names: vec![] };
        let r = choose_model(None, None, Some("/cfg/model.gguf"), Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap();
        assert_eq!((r.path.to_str().unwrap(), r.source), ("/cfg/model.gguf", ModelSource::Config));
        // …but it sits below the environment, so a one-off `SN_MODEL=` still wins over the file.
        let r = choose_model(None, Some("/env/model.gguf"), Some("/cfg/model.gguf"), Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap();
        assert_eq!(r.source, ModelSource::Env);
        let e = choose_model(None, None, Some("/cfg/moved.gguf"), Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap_err();
        assert!(e.iter().any(|t| t.contains("nova.json") && t.contains("no such file")), "{e:?}");
        assert!(e.iter().any(|t| t.contains("not consulted")), "{e:?}");
    }

    #[test]
    fn the_home_order_is_env_then_config_then_the_repository_then_xdg() {
        let xdg = PathBuf::from("/xdg");
        let repo = PathBuf::from("/repo/.sn-home");
        // The whole point of `sn_home_with` taking its inputs: the order is testable without a real
        // `$SN_HOME`, and the expected answer is part of the row.
        type Row = (Option<&'static str>, Option<&'static str>, Option<PathBuf>, (PathBuf, HomeSource));
        let cases: [Row; 5] = [
            (Some("/env-home"), Some("/cfg-home"), Some(repo.clone()), (PathBuf::from("/env-home"), HomeSource::Env)),
            (None, Some("/cfg-home"), Some(repo.clone()), (PathBuf::from("/cfg-home"), HomeSource::Config)),
            (None, None, Some(repo.clone()), (repo.clone(), HomeSource::Repo)),
            (None, None, None, (xdg.clone(), HomeSource::Xdg)),
            // A variable set to the empty string is not an answer; neither is a whitespace-only one.
            (Some("   "), None, Some(repo.clone()), (repo, HomeSource::Repo)),
        ];
        for (env, cfg, found, want) in cases {
            assert_eq!(sn_home_with(env, cfg, found, xdg.clone()), want);
        }
    }

    #[test]
    fn with_nothing_configured_the_error_lists_every_candidate_and_every_known_image() {
        // Through the pure resolver and the message builder, so the assertions do not depend on what
        // happens to be registered in `$SN_HOME` on the machine running the test.
        let fx = Fx { files: vec![], names: vec![] };
        let tried = choose_model(None, None, None, Path::new(DEFAULT), &fx.by_name(), &fx.exists()).unwrap_err();
        let e = model_not_found_message(None, &tried);
        for want in ["SN_MODEL", "models/default", "q4_k_m", "q4ag-src", "q4ag-double", "ln -sfn"] {
            assert!(e.contains(want), "the error text is missing {want}:\n{e}");
        }
    }

    #[test]
    fn the_known_image_names_are_unique_and_each_names_one_gguf() {
        let mut seen: Vec<&str> = Vec::new();
        for k in KNOWN_MODELS {
            assert!(!seen.contains(&k.alias), "duplicate alias {}", k.alias);
            seen.push(k.alias);
            assert!(k.file.ends_with(".gguf") && !k.file.contains('/'), "{}", k.file);
            assert!(!k.what.is_empty());
        }
        // A name that is not in the table resolves to nothing, so a typo is reported, not guessed.
        assert!(find_model_name("q4_k").is_none());
        assert!(find_model_name("no-such-image").is_none());
    }

    #[test]
    fn the_engine_tree_is_findable_from_a_test() {
        // The whole point: `Docs/` is outside the workspace, so it is *not* reachable from the
        // working directory - only from an ancestor of it.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        if root.join("Docs/golden/expected.tsv").is_file() {
            let hit = resolve_file("Docs/golden/expected.tsv").expect("the corpus is an ancestor");
            assert!(hit.is_absolute() && !hit.to_string_lossy().contains(".."));
            assert_eq!(std::fs::canonicalize(&hit).unwrap(), std::fs::canonicalize(root.join("Docs/golden/expected.tsv")).unwrap());
        }
    }
}
