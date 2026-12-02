//! `sn` — the SuperNova command line.
//!
//! `Docs/design-plan.md` §6 puts one binary in front of every phase:
//!
//! ```text
//!   sn dump --plan     execution plan + per-token weight budget   (Phase 1)
//!   sn ref             CPU reference forward + logits             (Phase 2)
//!   sn bench           kernel timing vs roofline                  (Phase 3+)
//!   sn bench-hip       standalone kernel micro-bench              (Phase 4+)
//! ```

use std::fmt::Write as _;

use sn_core::budget;
use sn_core::gguf::Gguf;
use sn_core::plan::{Hyperparams, Plan};

mod chat;
mod config;
mod convert;
mod model;
mod score;
mod serve;
mod text;

const USAGE: &str = "\
sn — SuperNova inference engine

usage:
  sn model [--json]                      the image `sn` would load with no --model, and its type census
                                         (--model M → $SN_MODEL → nova.json → models/default)
  sn config init [--out F] [--force]     write a nova.json with every option `sn` has, commented
  sn config show [--all]                 which config file is in effect, and what it changes
  sn config path                         the config file a command would read (nothing if none)
  sn dump --plan [<model.gguf>] [--json]     execution plan + per-token weight budget
  sn dump --tensors [<model.gguf>] [--json]  per-tensor table (name, dims, type, bytes)
  sn dump --meta [<model.gguf>]              GGUF metadata
  sn ref --model <model.gguf> (--tokens <id,id,...> | --tokens-file <f>)
         [--dump <dir>] [--dump-only p1,p2] [--iters N] [--limit-exec N] [--threads N] [--top N] [--json]
         [--logits-out <f>] [--f16-weights] [--f16-acts] [--kv-f16] [--attn-f16] [--rope-adjacent]
                                             reference forward + logits (Phase 2)
  sn hip [info|ops]                        device, slabs, kernel image (Phase 3);
                                         `ops --model M [--fused|--ladder]` counts a decode step (Phase 4)
  sn bench graph [--ops N] [--reps N]      the Phase 3 graph-replay gate
  sn bench fusion [--reps N]               fused mhc_route vs the fork's node sequence (Phase 4)
  sn gpu gemm --model M [--roles]  (--roles: resolve the role table and stop, no launches)                    every GEMV/GEMM shape in the model vs sn-core's dequant (Phase 5)
  sn bench gemm --model M [--gemm-t L]     GEMV bandwidth sweep, auto-pick table, GEMM throughput (Phase 5)
  sn gpu dq --model M [--rows N] [--samples F]  the q4_ag128 encoding gate: the device's reading of every
                                         role's representative tensor vs sn-core's dequant (awq-plan 12C)
  sn gpu kernels                           every Phase 4 kernel against its scalar oracle
  sn gpu phase6 --model M                  every cache/recurrence kernel against its scalar oracle
  sn gpu stages --model M --golden ID      replay the decode program one execution at a time and
                                         name the first one that leaves the Phase 2 stage dumps
  sn run [--model M] --golden ID [-n N] [--ctx C] [--kv f16|q8_0|q4_0]
         [--ref-tokens K] [--bench N] [--drop cls,..] [--drop-match label-substring]
         [--draft K] [--accept greedy|typical[:tau]] [--sp-check]
         [--raw|--fused]                   prefill + decode on the GPU; the Phase 6/7 gates
                                         (logits NMSE, t/s, per-class cost, VRAM).
                                         MTP speculation is opt-in (Docs/design-plan.md, Phase 9 gate):
                                         without --draft the engine decodes one token per pass; with it,
                                         --sp-check gates equivalence and SN_SPEC_TIME=1 times a cycle.
  sn gpu route --model M --dump DIR        the fused route vs Phase 2 stage dumps
                                         (dump with: sn ref --dump DIR --dump-only mhc.,l.,l_out.,gdn.,ffn.)

  sn convert hf --in <checkpoint-dir> --out <image.gguf> [--mtp quantize|f32] [--jobs N]
  sn convert splice --base <a.gguf> --other <b.gguf> --roles '<glob>,<glob>' --out <o.gguf>
                                         AWQ safetensors -> engine-native q4_ag128 image (AWQ phase B)
  sn score [--model M] [--top K] [--against prev.json] [--out out.json]
         (--golden id | -p TEXT | ids-file...)  cross-entropy/perplexity of a text under this model,
                                         and a quality diff against another model's saved rows (awq E)
  sn tokenize --model M [--no-parse-special] [--join] [--stats] [file...]
                                         text -> token ids (Phase 10.1); stdin when no file
  sn detokenize --model M [ids-file]      token ids -> bytes (Phase 10.1)
  sn tokens --model M [--sample TEXT]     vocabulary facts: specials, kinds, counts

With no `--model` (and no positional path) every command loads the image `sn model` prints:
$SN_MODEL, else the 'model' key of nova.json, else <home>/models/default. `Tools/install-models.sh`
registers and chooses it; `sn config` writes and explains nova.json.

Text is tokenised by SuperNova's own GGUF BPE; `Tools/tok` and `Tools/detok` are the oracles it is
measured against, not the implementation (Docs/design-plan.md §7 Phase 10.1).
";

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let out = run(&argv);
    match out {
        Ok(text) => {
            print!("{text}");
            std::process::exit(0);
        }
        Err(e) => {
            eprintln!("sn: error: {e}");
            std::process::exit(1);
        }
    }
}

fn run(argv: &[String]) -> sn_core::Result<String> {
    let flag = |n: &str| argv.iter().any(|a| a == n);
    let opt_val = |n: &str| -> Option<String> {
        argv.iter()
            .position(|a| a == n)
            .and_then(|i| argv.get(i + 1))
            .cloned()
    };
    let positional: Vec<String> = argv.iter().filter(|s| !s.starts_with('-')).cloned().collect();

    // The configuration is loaded once, before anything reads a key, so a `nova.json` that does not
    // parse (or names a key nothing reads) is one error naming the file — not a subtly different
    // symptom in each command that happens to look at it. Its `debug`/`gpu` keys become environment
    // variables for the readers inside `sn-hip`, which is where those switches have always lived.
    let cfg = config::load()?;
    sn_core::config::apply_env(&cfg);

    match argv.first().map(|s| s.as_str()) {
        None | Some("-h") | Some("--help") | Some("help") => Ok(USAGE.to_string()),
        Some("info") => Ok(info()),
        Some("model") => model::cmd_model(&opt_val),
        Some("config") => config::cmd_config(&positional, &opt_val, &flag),
        Some("dump") => {
            let m = model::choose(&opt_val, positional.get(1).cloned(), "sn dump (--plan|--tensors|--meta) <model.gguf>")?;
            let g = m.open()?;
            if flag("--meta") {
                dump_meta(&g)
            } else if flag("--tensors") {
                dump_tensors(&g, flag("--json"))
            } else if flag("--plan") {
                dump_plan(&g, flag("--json"))
            } else {
                Ok("sn: dump needs one of --plan / --tensors / --meta\n".into())
            }
        }
        Some("ref") => cmd_ref(argv, &positional, opt_val, flag),
        Some("run") => run::cmd_run(&positional, &opt_val),
        Some("score") => score::cmd_score(argv, &opt_val),
        Some("hip") => hip::cmd_hip(&positional, opt_val, flag),
        Some("gpu") => cmd_gpu(&positional, &opt_val, flag("--roles")),
        Some("bench") => hip::cmd_bench(&positional, opt_val),
        Some("deq") => cmd_deq(&positional, opt_val),
        Some("convert") => convert::cmd_convert(&positional, &opt_val, &flag),
        Some("tokenize") => text::cmd_tokenize(&positional, opt_val, flag),
        Some("detokenize") => text::cmd_detokenize(&positional, opt_val),
        Some("tokens") => text::cmd_tokens(&positional, opt_val),
        Some("chat") => chat::cmd_chat(argv, opt_val),
        Some("serve") => serve::cmd_serve(&positional, opt_val),
        Some(cmd) => Err(sn_core::Error::msg(format!(
            "unknown command '{cmd}' (try: sn --help)"
        ))),
    }
}

/// Phase 2 debug tool: write one dequantised weight row as text, for Tools/dequant_ref.py to
/// compare against a transliteration of GGML's own dequantiser.
fn cmd_deq(positional: &[String], opt_val: impl Fn(&str) -> Option<String>) -> sn_core::Result<String> {
    use std::io::Write as _;
    let m = model::choose(&opt_val, positional.get(1).cloned(), "sn deq --model <gguf> --tensor <name> --row N --out <f>")?;
    let path = m.path;
    let name = opt_val("--tensor").ok_or_else(|| sn_core::Error::msg("deq needs --tensor <name>"))?;
    let row = opt_val("--row")
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|_| sn_core::Error::msg("--row wants a non-negative integer"))?
        .unwrap_or(0);
    let out_path = opt_val("--out").ok_or_else(|| sn_core::Error::msg("deq needs --out <file>"))?;
    let g = Gguf::open(&path)?;
    let m = sn_core::dq::Mat::by_name(&g, &name)?;
    if row >= m.ne1 {
        return Err(sn_core::Error::msg(format!(
            "{name}: row {row} is outside the {} output rows",
            m.ne1
        )));
    }
    let mut v = vec![0.0f32; m.ne0];
    m.dequant_row(row, &mut v);
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(&out_path).map_err(|e| sn_core::Error::msg(format!("{out_path}: {e}")))?,
    );
    writeln!(f, "# dequantised row {row} of {name} ({} elements)", m.ne0)
        .map_err(|e| sn_core::Error::msg(format!("{out_path}: {e}")))?;
    for x in &v {
        writeln!(f, "{x:.9e}").map_err(|e| sn_core::Error::msg(format!("{out_path}: {e}")))?;
    }
    Ok(format!("{name} row {row}: {} values -> {out_path}\n", m.ne0))
}

/// Phase 2 reference forward: token ids in, logits out, optional per-stage dumps.
fn cmd_ref(
    argv: &[String],
    positional: &[String],
    opt_val: impl Fn(&str) -> Option<String>,
    flag: impl Fn(&str) -> bool,
) -> sn_core::Result<String> {
    let _ = argv;
    let m = model::choose(&opt_val, positional.get(1).cloned(), "sn ref --model <model.gguf> (--tokens <id,..> | --tokens-file <f>)")?;
    let path = m.path;
    let tokens = match (opt_val("--tokens"), opt_val("--tokens-file"), opt_val("--prompt-file")) {
        (Some(s), _, _) => parse_ids(&s)?,
        (_, Some(f), _) => parse_ids(&std::fs::read_to_string(&f)?)
            .map_err(|e| sn_core::Error::msg(format!("{f}: {e}")))?,
        // A "prompt file" is accepted when it holds ids; the GGUF BPE tokenizer is Phase 10.
        (_, _, Some(f)) => {
            let text = std::fs::read_to_string(&f)?;
            parse_ids(&text).map_err(|_| {
                sn_core::Error::msg(format!(
                    "{f}: no tokenizer in this build yet (Phase 10). Give token ids \
                     (--tokens / --tokens-file); Tools/tokenize.sh produces them from the reference tokenizer."
                ))
            })?
        }
        _ => return Err(sn_core::Error::msg("ref needs --tokens, --tokens-file or --prompt-file")),
    };
    if tokens.is_empty() {
        return Err(sn_core::Error::msg("no token ids given"));
    }
    let iters = match opt_val("--iters") {
        Some(v) => Some(v.parse::<usize>().map_err(|_| {
            sn_core::Error::msg(format!("--iters wants a positive integer, got {v}"))
        })?),
        None => None,
    };
    let threads = match opt_val("--threads") {
        Some(v) => Some(v.parse::<usize>().map_err(|_| {
            sn_core::Error::msg(format!("--threads wants a positive integer, got {v}"))
        })?),
        None => None,
    };
    let limit_exec = match opt_val("--limit-exec") {
        Some(v) => Some(v.parse::<usize>().map_err(|_| {
            sn_core::Error::msg(format!("--limit-exec wants a non-negative integer, got {v}"))
        })?),
        None => None,
    };
    let top = opt_val("--top")
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|_| sn_core::Error::msg("--top wants an integer"))?
        .unwrap_or(5);

    let t0 = std::time::Instant::now();
    let g = Gguf::open(&path)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let only: Vec<String> = opt_val("--dump-only")
        .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    let dump = sn_core::forward::Dumper::with_filter(
        opt_val("--dump").map(std::path::PathBuf::from), &only)?;
    let mut model = sn_core::forward::RefModel::new(&plan, &g)?;
    if let Some(t) = threads {
        model.set_threads(t);
    }
    model.set_limit_exec(limit_exec);
    model.set_f16_operands(flag("--f16-weights"), flag("--f16-acts"));
    model.set_kv_f16(flag("--kv-f16"));
    model.set_attn_f16(flag("--attn-f16"));
    model.set_rope_adjacent(flag("--rope-adjacent"));
    let logits = model.run(&tokens, iters, &dump)?;
    let elapsed = t0.elapsed();

    // `--logits-out` keeps the whole score vector for Tools/golden-check.py; the top-K table alone
    // is not enough to compute an NMSE against the reference distribution.
    if let Some(path) = opt_val("--logits-out") {
        use std::io::Write as _;
        let mut f = std::io::BufWriter::new(
            std::fs::File::create(&path)
                .map_err(|e| sn_core::Error::msg(format!("{path}: {e}")))?,
        );
        writeln!(f, "# logits for {} prompt token(s), mhc.iterations = {}", tokens.len(), iters.unwrap_or(plan.hp.mhc_iters))?;
        for v in &logits {
            writeln!(f, "{v:.9e}")
                .map_err(|e| sn_core::Error::msg(format!("{path}: {e}")))?;
        }
    }

    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));

    if flag("--json") {
        let tps = tokens.len() as f64 / elapsed.as_secs_f64();
        let mut j = Json::new();
        j.begin(None, "{");
        j.field("model", json_str(&path));
        j.field("tokenizer", json_str("reference /tokenize"));
        j.field_num("n_prompt_tokens", tokens.len());
        j.field_num("iters", iters.unwrap_or(plan.hp.mhc_iters));
        j.field_num("top_token", order[0]);
        j.field_num("top_logit", logits[order[0]]);
        j.field_num("seconds", elapsed.as_secs_f64());
        j.field_num("tokens_per_second", tps);
        j.begin(Some("top_k"), "[");
        for &i in order.iter().take(top) {
            j.begin(None, "{");
            j.field_num("token", i);
            j.field_num("logit", logits[i]);
            j.end("}");
        }
        j.end("]");
        j.end("}");
        return Ok(j.finish());
    }

    let mut s = String::new();
    writeln!(
        s,
        "reference forward: {} prompt token(s), mhc.iterations = {}, {} ms ({:.1} tok/s)",
        tokens.len(),
        iters.unwrap_or(plan.hp.mhc_iters),
        elapsed.as_millis(),
        tokens.len() as f64 / elapsed.as_secs_f64()
    )?;
    writeln!(s, "top {top} continuation tokens:")?;
    for (rank, &i) in order.iter().take(top).enumerate() {
        writeln!(s, "  {:>3}  token {i:<7} logit {:>9.4}", rank + 1, logits[i])?;
    }
    if let Some(d) = opt_val("--dump") {
        writeln!(s, "stage dumps written to {d}")?;
    }
    Ok(s)
}

/// "1,2,3" or one id per line, or any mix of whitespace, commas and colons.
/// `sn gpu kernels | route`: the Phase 4 measurement surface.
fn cmd_gpu(
    positional: &[String],
    opt_val: &impl Fn(&str) -> Option<String>,
    roles_only: bool,
) -> sn_core::Result<String> {
    match positional.get(1).map(|s| s.as_str()) {
        Some("kernels") => gpu::cmd_kernels(opt_val),
        Some("route") => gpu::cmd_route(positional, opt_val),
        Some("gemm") => gpu::cmd_gemm(opt_val, false, roles_only),
        Some("dq") => gpu::cmd_dq(opt_val),
        Some("phase6") => gpu::cmd_phase6(opt_val),
        Some("prefill") => gpu::cmd_prefill(opt_val),
        Some("pfstages") => gpu::cmd_pfstages(positional, opt_val),
        Some("stages") => gpu::cmd_stages(positional, opt_val),
        _ => Ok("sn gpu kernels
sn gpu route --model <gguf> --dump <dir> [--execs 4-11]
sn gpu gemm  --model <gguf>
sn gpu dq    --model <image> [--rows N] [--samples <file>]
sn gpu phase6 --model <gguf>
sn gpu prefill --model <gguf>
sn gpu stages --model <gguf> --golden <id> [--step N]
".into()),
    }
}

fn parse_ids(s: &str) -> sn_core::Result<Vec<u32>> {
    let mut out = Vec::new();
    for part in s.split(|c: char| c.is_whitespace() || c == ',' || c == ':') {
        if part.is_empty() {
            continue;
        }
        let v: u32 = part.parse().map_err(|_| {
            sn_core::Error::msg(format!(
                "expected a token id, got {part:?} (this build has no tokenizer yet)"
            ))
        })?;
        out.push(v);
    }
    Ok(out)
}

/// `sn info`: the build, and the image it would load — the one-line way to ask "which default am I
/// on?" (`Docs/custom-quant-plan.md` §5.1).
fn info() -> String {
    let mut s = String::new();
    writeln!(s, "SuperNova {}", env!("CARGO_PKG_VERSION")).unwrap();
    writeln!(s, "  target arch   : {}", std::env::consts::ARCH).unwrap();
    writeln!(
        s,
        "  implemented   : GGUF reader + execution plan + weight budget (Phases 0-1)"
    )
    .unwrap();
    writeln!(s, "  plan          : Docs/design-plan.md (Phase 0 baseline: Docs/baseline.md)").unwrap();
    s += &model_report();
    s
}

/// The default-model block, shared by `sn info` and `sn model --json` readers.
fn model_report() -> String {
    use sn_core::paths;
    let cfg = config::get();
    let mut s = String::new();
    writeln!(s).unwrap();
    match cfg.path() {
        Some(p) => writeln!(s, "config          : {} ({} keys set)", p.display(), cfg.set_keys().len()).unwrap(),
        None => writeln!(s, "config          : none (sn config init writes one)").unwrap(),
    }
    let (home, home_src) = paths::sn_home_with_source();
    writeln!(s, "model home      : {}  [from {}]", home.display(), home_src.label()).unwrap();
    writeln!(
        s,
        "model resolution: --model M → ${} → {} → models/default",
        paths::MODEL_ENV,
        sn_core::config::FILE
    )
    .unwrap();
    match paths::resolve_model(None, cfg.model().as_deref()) {
        Ok(r) => {
            writeln!(s, "  default         : {}  [{}]", r.path.display(), r.source.label()).unwrap();
            match Gguf::open(&r.path) {
                Ok(g) => writeln!(s, "  weights         : {}", sn_core::gguf::census_line(&g.census())).unwrap(),
                Err(e) => writeln!(s, "  weights         : {e}").unwrap(),
            }
        }
        Err(e) => {
            // The resolver's own text already lists every candidate, every known image and the
            // `ln -sfn` that would configure one; printing the table again would only double it.
            s.push_str(&e.to_string());
            s.push('\n');
            return s;
        }
    }
    writeln!(s, "  known images   :").unwrap();
    for (k, hit) in paths::known_models() {
        match hit {
            Some(p) => writeln!(s, "    {:<13} {}  [{}]", k.alias, k.what, p.display()).unwrap(),
            None => writeln!(s, "    {:<13} {}  [not found]", k.alias, k.what).unwrap(),
        }
    }
    s
}

/// Minimal JSON emitter: no dependency, and it keeps brace escaping out of format strings.
pub(crate) struct Json {
    s: String,
    indent: usize,
    first: bool,
}

impl Json {
    pub(crate) fn new() -> Self {
        Json { s: String::new(), indent: 0, first: true }
    }
    fn nl(&mut self) {
        self.s.push('\n');
        for _ in 0..self.indent {
            self.s.push_str("  ");
        }
    }
    fn sep(&mut self) {
        if !self.first {
            self.s.push(',');
        }
        self.first = false;
        self.nl();
    }
    pub(crate) fn begin(&mut self, key: Option<&str>, open: &str) {
        self.sep();
        if let Some(k) = key {
            write!(self.s, "{}: ", json_str(k)).unwrap();
        }
        self.s.push_str(open);
        self.indent += 1;
        self.first = true;
    }
    pub(crate) fn end(&mut self, close: &str) {
        self.indent -= 1;
        if !self.first {
            self.nl();
        }
        self.s.push_str(close);
        self.first = false;
    }
    /// `"key": <raw value text>`
    pub(crate) fn field(&mut self, key: &str, value: String) {
        self.sep();
        write!(self.s, "{}: {value}", json_str(key)).unwrap();
    }
    pub(crate) fn field_num(&mut self, key: &str, v: impl std::fmt::Display) {
        self.field(key, v.to_string());
    }
    pub(crate) fn finish(self) -> String {
        let mut s = self.s;
        s.push('\n');
        s
    }
}

fn dump_meta(g: &Gguf) -> sn_core::Result<String> {
    let mut s = String::new();
    writeln!(
        s,
        "file             : {} ({} bytes, GGUF v{}, align {})",
        g.path().display(),
        g.file_len(),
        g.version(),
        g.alignment
    )?;
    writeln!(s, "tensors          : {}", g.tensors().len())?;
    writeln!(s, "kv pairs         : {}", g.kv_len())?;
    writeln!(s, "data section     : {}", g.data_start)?;
    writeln!(s)?;
    for (k, v) in g.kv() {
        writeln!(s, "  {k:55} = {v}")?;
    }
    Ok(s)
}

fn dump_tensors(g: &Gguf, as_json: bool) -> sn_core::Result<String> {
    let mut s = String::new();
    if as_json {
        let mut j = Json::new();
        j.begin(None, "[");
        for t in g.tensors() {
            j.begin(None, "{");
            j.field("name", json_str(&t.name));
            j.field("dims", json_nums(&t.ne[..t.n_dims as usize]));
            j.field("type", json_str(&sn_core::qtypes::name(t.ty)));
            j.field_num("n_elts", t.n_elts());
            j.field_num("bytes", t.size);
            j.field_num("offset", t.offset);
            j.end("}");
        }
        j.end("]");
        j.end("}");
        return Ok(j.finish());
    }
    writeln!(
        s,
        "{:<48}{:>5}{:<20}{:<8}{:>14}{:>14}",
        "name", "dims", "shape", "type", "elements", "bytes"
    )?;
    for t in g.tensors() {
        let dims = &t.ne[..t.n_dims as usize];
        writeln!(
            s,
            "{:<48}{:>5}{:<20}{:<8}{:>14}{:>14}",
            t.name,
            dims.len(),
            format!("{dims:?}"),
            sn_core::qtypes::name(t.ty),
            t.n_elts(),
            t.size
        )?;
    }
    Ok(s)
}

fn dump_plan(g: &Gguf, as_json: bool) -> sn_core::Result<String> {
    let hp = Hyperparams::from_gguf(g)?;
    let plan = Plan::build(hp)?;
    let bud = budget::build(&plan, g)?;
    let hp = &plan.hp;

    if as_json {
        let mut j = Json::new();
        j.begin(None, "{");
        j.begin(Some("model"), "{");
        j.field("name", json_str(&hp.name));
        j.field("arch", json_str(&hp.arch));
        j.field("quant", json_str(&hp.quant_label));
        j.field("file", json_str(&g.path().display().to_string()));
        j.field_num("file_bytes", g.file_len());
        j.field_num("gguf_version", g.version());
        j.end("}");

        j.begin(Some("layers"), "{");
        j.field_num("n_layer_all", hp.n_layer_all);
        j.field_num("n_layer_nextn", hp.n_layer_nextn);
        j.field_num("n_layer", plan.n_layer);
        j.field_num("n_physical", plan.n_physical);
        j.field_num("n_physical_trunk", plan.n_physical - plan.hp.n_layer_nextn);
        j.field_num("extra_visits", plan.extra);
        j.field(
            "loop",
            format!("[{}, {}, {}]", hp.loop_start, hp.loop_end, hp.loop_count),
        );
        j.field(
            "mhc",
            format!(
                "{{\"start\": {}, \"end\": {}, \"iters\": {}, \"streams\": {}, \"pre_scale\": {}, \"fixed_identity\": {}}}",
                hp.mhc_start, hp.mhc_end, hp.mhc_iters, hp.mhc_streams, hp.mhc_pre_scale,
                hp.mhc_fixed_identity as u8
            ),
        );
        j.end("}");

        j.begin(Some("widths"), "{");
        j.field_num("n_embd", hp.n_embd);
        j.field_num("n_ffn", hp.n_ffn);
        j.field_num("n_head", hp.n_head);
        j.field_num("n_head_kv", hp.n_head_kv);
        j.field_num("head_dim", hp.head_dim);
        j.field_num("n_rot", hp.n_rot);
        j.field("rope_sections", json_nums(&hp.rope_sections.iter().map(|v| *v as u64).collect::<Vec<_>>()));
        j.field("rope", format!(
            "{{\"type\": {}, \"base\": {}, \"factor\": {}, \"original_ctx\": {}}}",
            json_str(&hp.rope_type), hp.rope_base, hp.yarn_factor, hp.ctx_orig
        ));
        j.field_num("d_conv", hp.d_conv);
        j.field_num("d_state", hp.d_state);
        j.field_num("n_group", hp.n_group);
        j.field_num("dt_rank", hp.dt_rank);
        j.field_num("d_inner", hp.d_inner);
        j.field_num("n_v_heads", hp.dims.n_v_heads);
        j.field_num("rms_eps", hp.rms_eps);
        j.field_num("vocab", hp.vocab);
        j.end("}");

        j.begin(Some("executions"), "{");
        j.field_num("total", plan.n_exec());
        j.field_num("gdn", plan.n_gdn_executions());
        j.field_num("full_attention", plan.n_attn_executions());
        j.field_num("mhc", plan.n_mhc_executions());
        j.field_num("mhc_routes", plan.n_mhc_executions() * 2);
        j.end("}");

        j.begin(Some("weights"), "{");
        j.field_num("tensors", bud.totals.n_tensors);
        j.field_num("stored_bytes", bud.totals.stored_bytes);
        j.field_num("bytes_per_token", bud.totals.bytes_per_token);
        j.field_num("bytes_per_token_gathered", bud.totals.bytes_per_token_gathered);
        j.field_num("gather_rows", bud.gather_rows);
        j.field("re_read_factor", format!("{:.6}", bud.totals.re_read_factor));
        j.end("}");

        j.begin(Some("caches"), "{");
        j.field_num("n_kv_layers", budget::n_kv_layers(&plan));
        j.field_num("kv_bytes_per_token_f16", budget::kv_bytes_per_token(&plan, 2));
        j.field_num("kv_bytes_per_token_f32", budget::kv_bytes_per_token(&plan, 4));
        j.field_num("kv_bytes_per_token_q8", budget::kv_bytes_per_token(&plan, 1));
        j.field_num("kv_bytes_per_token_unique_f16_diagnostic", budget::kv_bytes_per_token_unique(&plan, 2));
        j.field_num("gdn_state_bytes_per_sequence", budget::gdn_state_bytes(&plan));
        j.field_num("gdn_state_bytes_per_layer", budget::gdn_state_per_layer(&plan));
        j.field_num("gdn_state_bytes_unique_diagnostic", budget::gdn_state_bytes_unique(&plan));
        j.end("}");

        j.begin(Some("tensors"), "[");
        for r in &bud.rows {
            j.begin(None, "{");
            j.field("name", json_str(&r.name));
            j.field("class", json_str(&r.class));
            j.field("dims", json_nums(&r.dims[..r.n_dims]));
            j.field("type", json_str(&r.type_name));
            j.field_num("n_elts", r.n_elts);
            j.field_num("bytes", r.stored_bytes);
            if r.gguf_block == usize::MAX {
                j.field("gguf_block", "null".into());
            } else {
                j.field_num("gguf_block", r.gguf_block);
            }
            j.field_num("visits", r.visits);
            j.field_num("gather_rows", r.gather_rows);
            j.field_num("row_bytes", r.row_bytes);
            j.field_num("bytes_per_token", r.bytes_per_token);
                j.end("}");
        }
        j.end("]");
        j.end("}");
        return Ok(j.finish());
    }

    let mut s = String::new();
    writeln!(
        s,
        "model            : {} [{}]  {}",
        hp.name,
        hp.quant_label,
        g.path().display()
    )?;
    writeln!(
        s,
        "layers           : {} declared = {} trunk + {} MTP   physical {} (incl MTP)   loop [{},{}) x{}   extra visits {}",
        hp.n_layer_all, plan.n_layer, hp.n_layer_nextn, plan.n_physical,
        hp.loop_start, hp.loop_end, hp.loop_count, plan.extra
    )?;
    writeln!(
        s,
        "mHC              : blocks [{},{})   streams {}   sweeps {}   pre_scale {}   fixed_identity {}",
        hp.mhc_start, hp.mhc_end, hp.mhc_streams, hp.mhc_iters, hp.mhc_pre_scale, hp.mhc_fixed_identity
    )?;
    writeln!(
        s,
        "widths           : embd {} ffn {}   heads {}/{}x{} rope {}/{}   GDN inner {} state {} heads {}/{} conv {} dt {}",
        hp.n_embd, hp.n_ffn, hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot, hp.head_dim,
        hp.d_inner, hp.d_state, hp.dims.n_v_heads, hp.dims.n_k_heads, hp.d_conv, hp.dt_rank
    )?;
    writeln!(
        s,
        "rope             : {} base {} factor {} orig_ctx {} sections {:?}",
        hp.rope_type, hp.rope_base, hp.yarn_factor, hp.ctx_orig, hp.rope_sections
    )?;
    writeln!(
        s,
        "executions/token : {} = {} GDN + {} full-attn (incl {} MTP)   mHC routers {} ({} route applications)",
        plan.n_exec(),
        plan.n_gdn_executions(),
        plan.n_attn_executions(),
        hp.n_layer_nextn,
        plan.n_mhc_executions(),
        plan.n_mhc_executions() * 2
    )?;
    writeln!(s, "types            : {}", sn_core::gguf::census_line(&g.census()))?;
    writeln!(
        s,
        "weights          : {:.3} GB stored -> {:.3} GB streamed per token   (x{:.2} loop re-read)",
        bud.totals.stored_bytes as f64 / 1e9,
        bud.totals.bytes_per_token as f64 / 1e9,
        bud.totals.re_read_factor
    )?;
    if bud.totals.bytes_per_token_gathered > 0 {
        writeln!(
            s,
            "                   ^ of which {:.1} kB/token is a row gather, not streamed: {} rows of {} ({:.0} B each). Every other tensor is streamed whole on every visit, output.weight included.",
            bud.totals.bytes_per_token_gathered as f64 / 1e3,
            bud.gather_rows,
            budget::GATHERED_TABLES.join("/"),
            bud.totals.bytes_per_token_gathered as f64 / bud.gather_rows as f64
        )?;
    }
    writeln!(
        s,
        "caches           : {} KV layers (one per full-attn visit) = {}/token f16, {}/token q8   GDN state {:.1} MB/sequence ({} layers x {:.1} MB)",
        budget::n_kv_layers(&plan),
        budget::kv_bytes_per_token(&plan, 2),
        budget::kv_bytes_per_token(&plan, 1),
        budget::gdn_state_bytes(&plan) as f64 / 1e6,
        plan.n_gdn_executions(),
        budget::gdn_state_per_layer(&plan) as f64 / 1e6
    )?;

    writeln!(s)?;
    writeln!(s, "--- weight budget by class ---------------------------------------------")?;
    writeln!(
        s,
        "{:<40}{:>4}{:>13}{:>6}{:>12}",
        "class", "n", "stored MB", "exec", "MB/token"
    )?;
    for c in &bud.classes {
        writeln!(
            s,
            "{:<40}{:>4}{:>13.1}{:>6}{:>12.1}",
            c.class,
            c.n_tensors,
            c.stored_bytes as f64 / 1e6,
            if c.gather_rows > 0 {
                format!("{}r", c.gather_rows)
            } else {
                c.visits.to_string()
            },
            c.bytes_per_token as f64 / 1e6,
        )?;
    }
    writeln!(s)?;
    writeln!(
        s,
        "{:<40}{:>4}{:>13.1}{:>6}{:>12.1}",
        "TOTAL",
        bud.totals.n_tensors,
        bud.totals.stored_bytes as f64 / 1e6,
        0,
        bud.totals.bytes_per_token as f64 / 1e6
    )?;

    writeln!(s)?;
    writeln!(s, "--- execution plan ---------------------------------------------------")?;
    writeln!(
        s,
        "{:>7}{:>9}{:>11}{:>5}{:>4}  {:<12}",
        "logical", "physical", "gguf_blk", "mhc", "mtp", "attention"
    )?;
    for e in &plan.execs {
        writeln!(
            s,
            "{:>7}{:>9}{:>11}{:>5}{:>4}  {}",
            e.logical,
            e.physical,
            e.tensor_block,
            e.mhc as usize,
            e.mtp,
            if e.recurrent { "gdn" } else { "full" }
        )?;
    }
    Ok(s)
}

pub(crate) fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_nums<T: std::fmt::Display>(v: &[T]) -> String {
    let parts: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

mod gpu;
mod run;
mod hip;
