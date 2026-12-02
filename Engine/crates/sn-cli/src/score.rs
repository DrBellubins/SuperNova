//! `sn score`: read a text under a model, and compare two models' readings of it (AWQ phase E).
//!
//! The arithmetic lives in `sn-core::score` (pure, unit-tested); this file is the driver: one engine,
//! one prompt per ids file, one logits read-back per position. That read-back is exactly the thing
//! the serving path is careful never to do (design-plan §10.4: the head never leaves the device), and
//! it is fine here because this is a measurement command, not a request path — ~1 MB and ~120 µs per
//! scored token, against a model that is being loaded whole anyway.
//!
//! Why two runs rather than one: comparing the Q4_K_M GGUF with the `q4_ag128` image needs both weight
//! slabs, and 5.8 GiB + 4.5 GiB does not fit on this card. So each run writes a JSON of its rows and
//! the second one is compared against the first (`--against`), which also means a comparison can be
//! re-run months later against a frozen reference file.

use sn_core::error::{Error, Result};
use sn_core::plan::{Hyperparams, Plan};
use sn_core::score::{self, PromptScore, Scored};
use sn_hip::cache::KvKind;
use sn_hip::driver::{Engine, EngineCfg};

/// The prompt paths come out of `argv`, not out of `main`'s positional list: `--ctx 1024 --top 16`
/// puts `1024` and `16` in that list too, and a "prompt" that is the number 16 is a wrong answer
/// waiting to be scored. The rule is the usual one — an argument is a path unless it starts with `-`
/// or is the value that follows a flag.
pub fn cmd_score(argv: &[String], opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let paths: Vec<String> = argv
        .iter()
        .skip(1)
        .enumerate()
        .filter(|(_, a)| !a.starts_with('-'))
        .filter(|(i, _)| !argv[*i].starts_with('-')) // preceded by a flag: that is its value
        .map(|(_, a)| a.clone())
        .collect();
    // The first positional argument is the model exactly as it always was; only when nothing is
    // named at all does the default resolution apply (`Docs/custom-quant-plan.md` 5.1), so the
    // `sn score <ids> <ids>` form keeps scoring with the model it names.
    let chosen = crate::model::choose(
        opt_val,
        paths.first().cloned(),
        "sn score --model <gguf> [--top K] (--golden id | -p text | ids-file...)",
    )?;
    let g = chosen.open()?;
    let model = chosen.path;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;

    // ---- prompts ---------------------------------------------------------------------------
    // Ids files are the same ones every other corpus tool reads (`Docs/golden/tokens/*.ids`); a
    // prompt's *id* in the JSON is the ids-file stem, or the golden id, so two runs over the same
    // text line up without either side knowing the other's paths.
    let mut prompts: Vec<(String, Vec<u32>)> = Vec::new();
    for p in paths.iter().filter(|p| p != &&model) {
        let ids = sn_hip::driver::read_ids(p)?;
        if ids.is_empty() {
            return Err(Error::msg(format!("{p}: no token ids")));
        }
        let stem = std::path::Path::new(p)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| p.clone());
        prompts.push((stem, ids));
    }
    if let Some(id) = opt_val("--golden") {
        let e = crate::run::read_expected(&crate::run::expected_path(opt_val("--expected")), &id)?;
        prompts.push((id, e.prompt));
    }
    if let Some(text) = opt_val("-p").or_else(|| opt_val("--prompt")) {
        let ids = sn_core::bpe::Tokenizer::load(&g)?.encode(text.as_bytes(), true, false);
        prompts.push(("prompt".into(), ids));
    }
    if let Some(path) = opt_val("--ids") {
        let stem = std::path::Path::new(&path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.clone());
        prompts.push((stem, sn_hip::driver::read_ids(&path)?));
    }
    prompts.retain(|(_, ids)| !ids.is_empty());
    if prompts.is_empty() {
        return Err(Error::msg("sn score needs at least one prompt: --golden id, -p text, or ids files"));
    }

    let k: usize = opt_val("--top").and_then(|v| v.parse().ok()).unwrap_or(16);
    let n_ctx: usize = opt_val("--ctx").and_then(|v| v.parse().ok()).unwrap_or(2048);
    let longest = prompts.iter().map(|(_, ids)| ids.len()).max().unwrap_or(0);
    if longest + 2 > n_ctx {
        return Err(Error::msg(format!("--ctx {n_ctx} is shorter than the longest prompt ({longest} tokens)")));
    }

    let cfg = EngineCfg {
        n_ctx,
        n_seq: 1,
        n_snap: 0,
        kv: opt_val("--kv").map(|v| KvKind::parse(&v)).transpose()?.unwrap_or(KvKind::F16),
        fusion: sn_hip::driver::launchable_fusion(),
        drop_classes: Vec::new(),
        drop_match: None,
        n_chunk: 512,
        n_draft: 0,
    };
    let mut eng = Engine::open(&g, &plan, &cfg)?;

    let mut scored = Scored { model: model.clone(), prompts: Vec::new() };
    let mut out = String::new();
    let t0 = std::time::Instant::now();
    for (id, ids) in &prompts {
        eng.reset(0)?;
        let mut rows = Vec::new();
        // Score position i+1 — the token that actually followed — after feeding ids[..=i]. The last
        // token of the text has no target in this text, so it is not scored; feeding it would only
        // cost a step and a 1 MB read-back.
        for i in 0..ids.len() - 1 {
            eng.step(0, ids[i], i as u32)?;
            let logits = eng.logits()?;
            let mut r = score::score_row(&logits, ids[i + 1], k);
            r.pos = i + 1;
            rows.push(r);
        }
        let ps = PromptScore { id: id.clone(), rows };
        out += &format!(
            "{id:<24} {:>5} tok  mean CE {:7.4} nats  ppl {:9.3}\n",
            ids.len(),
            ps.mean_ce(),
            ps.mean_ce().exp()
        );
        scored.prompts.push(ps);
    }
    let secs = t0.elapsed().as_secs_f64();
    out += &format!(
        "\n{} prompts, {} scored positions in {secs:.1} s\noverall mean CE {:.4} nats  ppl {:.3}\n",
        scored.prompts.len(),
        scored.positions(),
        scored.mean_ce(),
        scored.ppl()
    );

    // ---- the comparison half --------------------------------------------------------------------
    if let Some(path) = opt_val("--against") {
        let text = std::fs::read_to_string(&path)?;
        let ref_ = score::from_json(&sn_core::json::Json::parse(&text)?)?;
        let d = score::compare(&ref_, &scored)?;
        let (dis, ranked) = d.disagreements();
        out += &format!(
            "\nvs {}\n  perplexity      {} -> {}  (Δ mean CE {:+.4} nats/token, {} -> {} nats)\n",
            path,
            ref_.model,
            scored.model,
            d.delta_ce(),
            d.mean_ce_a,
            d.mean_ce_b,
        );
        out += &format!(
            "  top-1 agreement {}/{} = {:.1} %   top-{} overlap {:.1} %\n",
            d.agree,
            d.positions,
            100.0 * d.agreement(),
            k,
            100.0 * d.topk_overlap(),
        );
        out += &format!(
            "  max |d log p| over shared top-{k} candidates: {:.4} nats\n",
            d.worst_dlp()
        );
        out += &format!(
            "  argmax disagreements: {dis} ({ranked} of them keep the reference's top-1 inside the top-{k})\n",
        );
        for p in &d.prompts {
            out += &format!(
                "    {:<24} {:>4} pos  agree {:>4} {:>5.1} %  dCE {:+7.4}  overlap {:>5.1} %  max dlp {:.4}\n",
                p.id,
                p.positions,
                p.agree,
                if p.positions > 0 { 100.0 * p.agree as f64 / p.positions as f64 } else { 0.0 },
                if p.positions > 0 { p.ce_sum / p.positions as f64 } else { 0.0 },
                if p.topk_seen > 0 { 100.0 * p.topk_overlap as f64 / p.topk_seen as f64 } else { 0.0 },
                p.max_dlp,
            );
        }
    }

    if let Some(path) = opt_val("--out") {
        std::fs::write(&path, score::to_json(&scored).dump())?;
        out += &format!("\nwrote {} ({} positions, top-{})\n", path, scored.positions(), k);
    }
    Ok(out)
}
