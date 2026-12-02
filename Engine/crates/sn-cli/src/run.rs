//! `sn run`: the Phase 6 deliverable — prefill and decode a prompt end-to-end on the GPU.
//!
//! Token ids in, token ids out. The GGUF BPE tokenizer is Phase 10 work (design-plan §7), so the
//! prompt comes from `Docs/golden/tokens/*.ids` (produced by `Tools/tok`, the reference tokenizer)
//! or from `-t`. `--expect <golden-id>` scores the first sampled token against the fork's own
//! top-1 from `Docs/golden/expected.tsv`, and `--ref-tokens N` runs the Phase 2 scalar reference
//! over the same prompt and reports the logits NMSE — the two halves of the Phase 6 gate.

use sn_core::error::{Error, Result};
use sn_core::plan::{Hyperparams, Plan};
use sn_hip::cache::KvKind;
use sn_hip::driver::{Engine, EngineCfg};

/// `--grammar` accepts GBNF inline or a file: `@path`, a bare path, or the text itself (recognised by
/// the `::=` a rule always contains, so a one-line grammar can be typed on the command line).
fn inline_or_file(v: &str) -> Result<String> {
    if let Some(p) = v.strip_prefix('@') {
        return Ok(std::fs::read_to_string(p)?);
    }
    if v.contains("::=") {
        return Ok(v.to_string());
    }
    Ok(std::fs::read_to_string(v)?)
}

/// One row of `Docs/golden/expected.tsv`.
pub struct Expected {
    pub id: String,
    pub prompt: Vec<u32>,
    pub top1: u32,
    pub top8: Vec<(u32, f32)>,
}

/// The frozen corpus is kept at the repository root (`Docs/`), outside this workspace, so its
/// default location is found by search rather than assumed to be under the working directory —
/// `Engine/target/release/sn` and `cargo test` run from different directories. `--expected <path>`
/// is always used verbatim; this only decides what happens when it is not given.
pub const DEFAULT_EXPECTED: &str = "Docs/golden/expected.tsv";

pub fn expected_path(explicit: Option<String>) -> String {
    explicit.unwrap_or_else(|| {
        sn_core::paths::resolve_file(DEFAULT_EXPECTED)
            .map(|p| p.to_string_lossy().into_owned())
            // Not in this tree: report the path the caller would have had to pass.
            .unwrap_or_else(|| DEFAULT_EXPECTED.to_string())
    })
}

pub fn read_expected(path: &str, id: &str) -> Result<Expected> {
    let text = std::fs::read_to_string(path)?;
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let mut f = line.split('\t');
        let (Some(gid), Some(ids), Some(top1)) = (f.next(), f.next(), f.next()) else { continue };
        if gid != id {
            continue;
        }
        let prompt = ids.split(',').filter_map(|t| t.trim().parse::<u32>().ok()).collect();
        let top1 = top1
            .trim()
            .parse::<u32>()
            .map_err(|_| Error::msg(format!("{path}: bad top1 for {id}")))?;
        let top8 = f
            .next()
            .unwrap_or("")
            .split_whitespace()
            .filter_map(|s| {
                let (a, b) = s.split_once(':')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            })
            .collect();
        return Ok(Expected { id: gid.to_string(), prompt, top1, top8 });
    }
    Err(Error::msg(format!("{path}: no golden prompt named {id}")))
}

pub fn cmd_run(positional: &[String], opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let flag = |n: &str| positional.iter().any(|a| a == n) || std::env::args().any(|a| a == n);
    // `--golden p1-capital` puts the golden id in `positional` too, so a positional model path is
    // only accepted if it is not that id.
    let golden = opt_val("--golden").or_else(|| opt_val("--expect"));
    let model = crate::model::choose(
        opt_val,
        positional.get(1).cloned().filter(|p| Some(p.as_str()) != golden.as_deref()),
        "sn run --model <gguf> (-t ids | --golden id) [-n N]",
    )?;
    let g = model.open()?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;

    // ---- the prompt ---------------------------------------------------------------------
    // `nova.json`'s `run` section is what each of these flags would otherwise default to; a flag on
    // the command line still wins, and the value reaches the same parser either way.
    let conf = crate::config::get();
    let rv = |key: &str| conf.text(&["run", key]);
    let expected_path = expected_path(opt_val("--expected").or_else(|| rv("expected")));
    let mut expect: Option<Expected> = None;
    let prompt: Vec<u32> = if let Some(id) = &golden {
        let e = read_expected(&expected_path, id)?;
        let out = e.prompt.clone();
        expect = Some(e);
        out
    } else if let Some(path) = opt_val("--ids") {
        sn_hip::driver::read_ids(&path)?
    } else if let Some(list) = opt_val("-t").or_else(|| opt_val("--tokens")) {
        list.split(',').filter_map(|t| t.trim().parse::<u32>().ok()).collect()
    } else if let Some(text) = opt_val("-p").or_else(|| opt_val("--prompt")) {
        // Phase 10.1 made this possible: `-p` used to point at `Tools/tok`. Special tokens are
        // honoured (`parse_special`), because a prompt typed as `<|im_end|>` means the token, and
        // nothing is added implicitly: `add_bos_token` is false in this checkpoint, and the chat
        // framing is `sn chat`'s job, not this one's.
        sn_core::bpe::Tokenizer::load(&g)?.encode(text.as_bytes(), true, false)
    } else if let Some(text) = opt_val("--text") {
        return Err(Error::msg(format!(
            "{text:?} is not a token id; use -p \"{text}\" for text, or --ids / -t for ids"
        )));
    } else {
        return Err(Error::msg("sn run needs --golden <id>, --ids <file> or -t 1,2,3"));
    };
    if prompt.is_empty() {
        return Err(Error::msg("the prompt has no tokens"));
    }

    let n_new: usize = opt_val("-n").or_else(|| opt_val("--max-new")).or_else(|| rv("max_new_tokens")).unwrap_or("8".into()).parse().unwrap_or(8);
    let n_ctx: usize = opt_val("--ctx").or_else(|| rv("ctx")).unwrap_or("2048".into()).parse().unwrap_or(2048);
    let n_seq: usize = opt_val("--seq").or_else(|| rv("seq")).unwrap_or("1".into()).parse().unwrap_or(1);
    let n_snap: usize = opt_val("--snap").or_else(|| rv("snap")).unwrap_or("1".into()).parse().unwrap_or(1);
    let kv = match opt_val("--kv").or_else(|| rv("kv")) { Some(v) => KvKind::parse(&v)?, None => KvKind::F16 };
    // `--raw` compiles the program with nothing fused: every step of §2 is a separate launch. It
    // exists to answer "is this difference the fusion or the maths?" without rebuilding anything.
    let fusion = if flag("--raw") {
        sn_hip::decode::Fusion::RAW
    } else if flag("--fused") {
        sn_hip::decode::Fusion::FUSED
    } else {
        sn_hip::driver::launchable_fusion()
    };
    let cfg = EngineCfg {
        n_ctx,
        n_seq,
        n_snap,
        kv,
        fusion,
        drop_classes: opt_val("--drop").or_else(|| rv("drop"))
            .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
            .unwrap_or_default(),
        drop_match: opt_val("--drop-match").or_else(|| rv("drop_match")),
        n_chunk: opt_val("--chunk").or_else(|| rv("chunk")).and_then(|v| v.parse::<usize>().ok()).unwrap_or(512),
        // Phase 9: `--draft K` opens the engine with a K-token MTP lookahead. It is an `open`-time
        // number, not a per-call one: it sizes the GDN snapshot slots, the MTP block's KV region, the
        // multi-row logits buffer and the verify program.
        n_draft: opt_val("--draft").or_else(|| rv("draft")).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0),
    };
    // The accept rule. Greedy is the default because it is the rule the Phase 9 gate is written in
    // ("output bit-identical to non-speculative decoding"), and `--accept typical[:tau]` asks for the
    // distribution-aware rule, which costs a logits read-back per verified row.
    let accept = match opt_val("--accept").or_else(|| rv("accept")).as_deref() {
        None => sn_hip::driver::Accept::Greedy,
        // `greedy` carries no argument, so it never reaches split_once(':') - match it before.
        Some("greedy") => sn_hip::driver::Accept::Greedy,
        Some(v) => match v.split_once(':') {
            Some(("typical", tau)) => sn_hip::driver::Accept::Typical { tau: tau.parse().unwrap_or(1.0) },
            _ => return Err(Error::msg(format!(
                "--accept wants 'greedy' or 'typical[:tau]', not {v:?}"
            ))),
        },
    };
    if cfg.n_draft + 1 > sn_hip::gemm::MAX_ROW_GEMV_ROWS {
        return Err(Error::msg(format!(
            "--draft {} needs a verify program of {} token rows; the row GEMVs carry at most {} (gemm::MAX_ROW_GEMV_ROWS = SN_ROWS_MAX in phase5.hip)",
            cfg.n_draft,
            cfg.n_draft + 1,
            sn_hip::gemm::MAX_ROW_GEMV_ROWS
        )));
    }
    if opt_val("--accept").or_else(|| rv("accept")).is_some() && cfg.n_draft == 0 {
        return Err(Error::msg("--accept only means something with --draft K"));
    }
    let seed: u64 = opt_val("--seed").or_else(|| rv("seed")).and_then(|v| v.parse().ok()).unwrap_or(0x5EED);
    // The chunk the run actually uses: `--chunk 0` keeps the per-token prefill loop.
    let chunk = cfg.n_chunk;

    let t0 = std::time::Instant::now();
    let mut eng = Engine::open(&g, &plan, &cfg)?;
    let open_secs = t0.elapsed().as_secs_f64();

    let mut out = String::new();
    out += &format!("{}\n", eng.substrate().dev.info);
    out += &format!("{}\n", model.banner(&g));
    out += &format!("plan: {} executions, {} physical blocks\n", plan.n_exec(), plan.n_physical);
    if let Some(il) = plan.execs.iter().position(|e| e.mtp != 0) {
        out += &format!(
            "MTP block: execution {il} (tensor block {}, {} nextn layer(s)){}\n",
            plan.execs[il].tensor_block,
            plan.hp.n_layer_nextn,
            if cfg.n_draft > 0 { format!(" - drafting {} token(s) ahead", cfg.n_draft) } else { " - not used".to_string() },
        );
    }
    out += &format!(
        "engine: {} sequences, {} token regions, KV type {}, prefill chunk up to {} — weights {} in {:.1} s\n",
        n_seq,
        n_ctx,
        kv.name(),
        cfg.n_chunk,
        sn_hip::human(eng.weights_len),
        open_secs
    );
    out += &eng.cache_report();
    // `SN_LOAD_TRACE=1`: what the open actually cost, per element type (`Docs/awq-plan.md` §9).
    let lr = eng.substrate().load_report();
    if !lr.is_empty() {
        out += lr;
    }
    // Phase 7's VRAM half of the gate is a number about the *device*, not about the layout: what is
    // actually left after the weight slab and both arenas are allocated.
    let (free, total) = eng.substrate().free_device_memory()?;
    out += &format!(
        "vram: {} of {} device memory in use (weights + arenas), {} free\n",
        sn_hip::human(total - free),
        sn_hip::human(total),
        sn_hip::human(free)
    );
    let spec = eng.program(0);
    out += &format!(
        "program: {} ops per token ({} launches), {} ops including pinned copies\n",
        spec.len(),
        eng.ops_for(0),
        spec.len() + spec.inputs.len()
    );
    for (class, n) in spec.counts() {
        out += &format!("  {class:<8} {n:>5}\n");
    }

    // ---- `--say`: generate text, and stop like a request does -----------------------------------
    //
    // Everything above is token ids in, token ids out, because that is what the golden gates and the
    // Phase 9 comparisons compare. `--say` is the request-level path instead (design-plan §10.4): the
    // stopping rules, the on-device sampler whenever a sampler flag is given, decoded text on stdout.
    if flag("--say") {
        let tk = sn_core::bpe::Tokenizer::load(&g)?;
        let mut sp = sn_core::sampler::Params::default();
        // A sampler flag means the sampled graph, even when its value is the default: the flag is the
        // user's intent, and the graph choice follows it.
        let sampling = ["--temperature", "--top-k", "--top-p", "--min-p", "--typ-p", "--repeat-penalty", "--frequency-penalty", "--presence-penalty", "--repeat-last-n", "--seed", "--logprobs"]
            .iter()
            .any(|n| opt_val(n).is_some());
        let num = |name: &str, dst: &mut f32| -> Result<()> {
            if let Some(v) = opt_val(name) {
                *dst = v.parse().map_err(|_| Error::msg(format!("{name} wants a number, got {v:?}")))?;
            }
            Ok(())
        };
        let int = |name: &str, dst: &mut i32| -> Result<()> {
            if let Some(v) = opt_val(name) {
                *dst = v.parse().map_err(|_| Error::msg(format!("{name} wants an integer, got {v:?}")))?;
            }
            Ok(())
        };
        num("--temperature", &mut sp.temp)?;
        num("--top-p", &mut sp.top_p)?;
        num("--min-p", &mut sp.min_p)?;
        num("--typ-p", &mut sp.typ_p)?;
        num("--repeat-penalty", &mut sp.repeat)?;
        num("--frequency-penalty", &mut sp.freq)?;
        num("--presence-penalty", &mut sp.present)?;
        int("--top-k", &mut sp.top_k)?;
        int("--repeat-last-n", &mut sp.penalty_last_n)?;
        if let Some(v) = opt_val("--seed") {
            sp.seed = v.parse().unwrap_or(0);
        }
        if let Some(v) = opt_val("--logprobs") {
            sp.n_probs = v.parse().unwrap_or(0);
        }
        if sampling {
            eng.enable_sampler()?;
        }
        // The checkpoint's own end-of-turn id unless the caller overrides it; `--eos ''` turns the
        // rule off, which is what a completion that has to run past the turn marker wants.
        let eos: Vec<u32> = match opt_val("--eos") {
            Some(v) => v
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<u32>())
                .collect::<std::result::Result<_, _>>()
                .map_err(|_| Error::msg("--eos wants comma-separated token ids"))?,
            None => vec![tk.vocab.eos as u32],
        };
        let stops: Vec<String> = opt_val("--stop")
            .map(|v| v.split(',').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect())
            .unwrap_or_default();
        let stop = sn_core::stop::Stop::new(eos, &stops);
        // `--grammar` / `--json-schema`: constrained decoding (design-plan §10.4 item 4). A grammar
        // implies the sampled program — an argmax cannot be steered by a mask it never consults.
        let grammar_src = match (opt_val("--grammar"), opt_val("--json-schema")) {
            (Some(g), _) => Some(inline_or_file(&g)?),
            (None, Some(p)) => Some(sn_core::grammar::schema_grammar(&std::fs::read_to_string(p)?)?),
            (None, None) => None,
        };
        let mut dec = |ids: &[u32]| tk.decode(ids);
        let say0 = std::time::Instant::now();
        let done = match &grammar_src {
            None => eng.generate_request(0, &prompt, chunk.max(1), &sp, &stop, n_new, &mut dec)?,
            Some(src) => {
                let g = sn_core::grammar::Grammar::parse(src)?;
                g.check()?;
                eng.enable_sampler()?;
                let mut c = sn_hip::generate::Constraint::new(&g);
                eprintln!("grammar: {} rules, root = {}", g.rule_count(), g.describe(g.start()));
                eng.generate_constrained(
                    0,
                    &prompt,
                    chunk.max(1),
                    &sp,
                    &stop,
                    n_new,
                    &mut c,
                    &tk.vocab,
                    &mut dec,
                )?
            }
        };
        let secs = say0.elapsed().as_secs_f64();
        out += "\n--- generated ---\n";
        out += &String::from_utf8_lossy(&done.text);
        out += &format!(
            "\n--- {} tokens in {:.2} s ({:.2} t/s), stop reason {:?}{} ---\n",
            done.ids.len() - prompt.len(),
            secs,
            (done.ids.len() - prompt.len()) as f64 / secs,
            done.reason,
            // Only when finite: on the constrained path the staged normalisation is known-wrong (the
            // open item in Docs/design-plan.md 10.4), and printing `inf` reads like a model result.
            if sampling && done.logprobs.first().is_some_and(|v| v.is_finite()) {
                format!(", first logprob {:.4}", done.logprobs[0])
            } else {
                String::new()
            },
        );
        if grammar_src.is_some() {
            let per = done.mask_ms / (done.ids.len() - prompt.len()).max(1) as f64;
            out += &format!(
                "--- masks: {:.1} ms/token on the host ({:.1} ms total), last mask allowed {} of {} tokens ---\n",
                per,
                done.mask_ms,
                done.allowed_last,
                tk.vocab.n_vocab
            );
        }
        return Ok(out);
    }

    // ---- run ----------------------------------------------------------------------------
    let mut log = Vec::new();
    let mut spec_report: Option<sn_hip::driver::SpecStats> = None;
    let run0 = std::time::Instant::now();
    let sampled = if cfg.n_draft > 0 {
        eng.generate_spec(0, &prompt, n_new, chunk.max(1), accept, seed, false, |pos, tok, _| {
            log.push(format!("  pos {pos:>4} -> {}", tok));
        })
        .map(|(t, st)| {
            spec_report = Some(st);
            t
        })?
    } else {
        eng.generate(0, &prompt, n_new, chunk, |pos, tok, _| {
            log.push(format!("  pos {pos:>4} -> {}", tok));
        })?
    };
    let run_secs = run0.elapsed().as_secs_f64();
    // What was actually committed to the sequence - not what was asked for, and not counting the
    // extra sample `sampled` carries for the position past the budget. The rate below is *token
    // positions per second including prefill*, which chunked prefill inflates (696 prompt tokens are
    // 2 replays at --chunk 512): `--bench N` is the decode rate, `SN_SPEC_TIME=1` the per-cycle split.
    let decoded = eng.sessions().len(0).saturating_sub(prompt.len());
    let positions = prompt.len() + decoded;
    out += &format!(
        "\nprompt: {} tokens, decoded {} ({} token positions in {:.2} s = {:.2} t/s including prefill; --bench N for the decode rate)\n",
        prompt.len(),
        decoded,
        positions,
        run_secs,
        positions as f64 / run_secs
    );
    out += &format!("first sample after prompt: {}\n", sampled[0]);
    out += &format!("continuation: {}\n", sampled.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "));
    out += &log.join("\n");
    // Phase 9: the acceptance rate is a reported number, not a footnote (design-plan §7 Phase 9:
    // "measure acceptance rate and tune draft length"). A rate near zero means the MTP program is
    // wired wrong rather than merely unhelpful, and this is the only signal that catches it without
    // an MTP oracle.
    if let Some(st) = &spec_report {
        out += &format!(
            "\nspeculative decoding: draft {} tokens, {} cycles, accepted {}/{} drafts = {:.1} %, mean {:.2} tokens per verify step, rollbacks {}\n",
            cfg.n_draft,
            st.cycles,
            st.accepted,
            st.drafted,
            100.0 * st.accept_rate(),
            st.per_cycle(),
            st.rolled_back,
        );
        out += &format!("  accepted-per-cycle histogram: {}
", st.hist.iter().enumerate().map(|(a, n)| format!("{a}:{n}")).collect::<Vec<_>>().join(" "));
        out += &format!("  accept rule: {}\n", match accept { sn_hip::driver::Accept::Greedy => "greedy (a draft is kept only if it is the model's own argmax)".to_string(), sn_hip::driver::Accept::Typical { tau } => format!("typical (tau = {tau})") });
    }
    out += &format!("\ncaches after the run:\n{}", eng.sessions_mut().report());

    // ---- the gate halves ----------------------------------------------------------------
    // `--bench N`: N graph replays with device events and nothing else in the loop. This is the
    // Phase 7 number (t/s at a given n_ctx); with `--drop <class>` the difference between two runs
    // is what that class costs, which is the no-profiler version of "stop and profile".
    if let Some(n) = opt_val("--bench").and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0) {
        let ms = eng.bench_replay(0, n)?;
        out += &format!(
            "\nbench: {} replays of a {}-launch program in {:.1} ms = {:.3} ms/token = {:.2} t/s{}\n",
            n,
            eng.ops_for(0),
            ms,
            ms / n as f64,
            n as f64 / (ms / 1e3),
            if cfg.drop_classes.is_empty() {
                String::new()
            } else {
                format!(" (classes dropped: {:?})", cfg.drop_classes)
            }
        );
    }

    // ---- the Phase 9 gate half ---------------------------------------------------------
    // `--sp-check`: run the same prompt twice, once without speculation and once with the MTP block
    // drafting `--draft K` tokens ahead, and compare what each emits: the token ids (the gate the
    // design plan writes as "output bit-identical to non-speculative decoding at the same seed") and
    // the logits each emitted token was chosen from (the stronger form: it says *why* the tokens are
    // the same, and separates "same argmax" from "same distribution"). Two engines, because the GDN
    // state is not a length - a second run in the same engine would start from the first one's
    // recurrent state, which is exactly the kind of stale-state bug Phase 8 named.
    if flag("--sp-check") && cfg.n_draft > 0 {
        let n = n_new.min(32).max(cfg.n_draft + 2);
        // One engine, two clean runs: `Engine::reset` zeroes this sequence's GDN regions as well as
        // its lengths, which is what makes re-running a prompt in the same engine a comparison and
        // not a stale-state artifact (and why a second engine is not needed - the weights alone are
        // 5.5 GiB, and a second copy does not fit on this device).
        let mut ta: Vec<u32> = Vec::new();
        let mut la: Vec<Vec<f32>> = Vec::new();
        eng.reset(0)?;
        eng.generate_with(0, &prompt, n, chunk.max(1), true, |_, tok, lg| {
            ta.push(tok);
            la.push(lg.to_vec());
        })?;
        let mut tb: Vec<u32> = Vec::new();
        let mut lb: Vec<Vec<f32>> = Vec::new();
        eng.reset(0)?;
        eng.generate_spec(0, &prompt, n, chunk.max(1), accept, seed, true, |_, tok, lg| {
                tb.push(tok);
                lb.push(lg.to_vec());
            })
            .map(|(t, st)| {
                spec_report = Some(st);
                t
            })?;
        let first_diff = ta.iter().zip(tb.iter()).position(|(x, y)| x != y);
        let mut worst = 0f64;
        let mut worst_at = 0usize;
        for (i, (x, y)) in la.iter().zip(lb.iter()).enumerate() {
            if x.len() != y.len() || y.is_empty() {
                continue;
            }
            let n = sn_core::oracle::nmse(x, y);
            if n > worst {
                worst = n;
                worst_at = i;
            }
        }
        out += &format!(
            "\nspeculative vs greedy: {} tokens vs {} tokens, first difference {}, logits NMSE worst {worst:.3e} at token {worst_at} (gate 1e-6); acceptance {:.1} %, mean {:.2} tokens per verify step\n",
            ta.len(),
            tb.len(),
            match first_diff {
                None => "none".to_string(),
                Some(i) => format!("{i} ({} vs {})", ta[i], tb[i]),
            },
            100.0 * spec_report.as_ref().map(|s| s.accept_rate()).unwrap_or(0.0),
            spec_report.as_ref().map(|s| s.per_cycle()).unwrap_or(0.0),
        );
        out += &format!("GATE (speculative equivalence): {}\n", if first_diff.is_none() && worst < 1e-6 { "PASS" } else { "FAIL" });
    }

    // ---- the Phase 8 gate half ---------------------------------------------------------
    // `--pp-check`: run the prompt twice, once through the per-token loop and once through the
    // chunked program, and compare the logits the last token produces. Same model, same caches,
    // same arithmetic; the only difference is the batching, so this is the gate the plan writes as
    // "output still matching the naive path".
    if flag("--pp-check") && chunk >= 2 {
        eng.reset(0)?;
        for (p, &tok) in prompt.iter().enumerate() {
            eng.step(0, tok, p as u32)?;
        }
        let naive = eng.logits()?;
        let naive_top = eng.sampled()?;
        eng.reset(0)?;
        let t0 = std::time::Instant::now();
        eng.prefill(0, &prompt, chunk)?;
        let pp_secs = t0.elapsed().as_secs_f64();
        let chunked = eng.logits()?;
        let chunked_top = eng.sampled()?;
        let nmse = sn_core::oracle::nmse(&chunked, &naive);
        let out_tok = format!("{nmse:.3e}");
        out += &format!(
            "\nprefill {} tokens in chunks of {chunk}: {:.3} s = {:.1} t/s\n",
            prompt.len(),
            pp_secs,
            prompt.len() as f64 / pp_secs
        );
        out += &format!(
            "chunked vs per-token logits: NMSE {} (gate 1e-4); top-1 {} vs {} -> {}\nGATE (prefill agreement): {}\n",
            out_tok,
            chunked_top,
            naive_top,
            if chunked_top == naive_top { "SAME" } else { "DIFFER" },
            if nmse <= 1e-4 { "PASS" } else { "NOT MET" }
        );
    }

    if let Some(e) = &expect {
        let got = sampled[0];
        let ok = got == e.top1;
        out += &format!(
            "\ngolden {}: engine top-1 {} vs fork top-1 {} -> {}\n",
            e.id,
            got,
            e.top1,
            if ok { "MATCH" } else { "DIFFER" }
        );
        if let Some((id2, lp)) = e.top8.first() {
            out += &format!("  fork's top-1 was {id2} at logprob {lp:.4}\n");
        }
    }

    if let Some(n) = opt_val("--ref-tokens").map(|v| v.parse::<usize>().unwrap_or(0)).filter(|n| *n > 0) {
        let take = n.min(prompt.len());
        let mut lmse = 0.0f64;
        let n_runs = take.clamp(1, 8);
        for k in 1..=n_runs {
            let mut rm = sn_core::forward::RefModel::new(&plan, &g)?;
            rm.set_kv_f16(true); // the engine's cache type; the rounding is the same on both sides
            rm.set_threads(8);
            let want = rm.run(&prompt[..k], None, &sn_core::forward::Dumper::none()?)?;
            // Re-run the engine over the same prefix on a fresh sequence's state.
            eng.reset(0)?;
            for (p, &tok) in prompt[..k].iter().enumerate() {
                eng.step(0, tok, p as u32)?;
            }
            let got = eng.logits()?;
            let nmse = sn_core::oracle::nmse(&got, &want);
            lmse = lmse.max(nmse);
            out += &format!("\nlogits vs Phase 2 reference at token {k}: NMSE {nmse:.3e} (gate 1e-4)\n");
        }
        out += &format!("\nworst logits NMSE over {n_runs} positions: {lmse:.3e}\nGATE (logits): {}\n", if lmse <= 1e-4 { "PASS" } else { "NOT MET" });
    }

    Ok(out)
}

/// `sn bench pp` / `sn bench tg` (design-plan §7 Phase 8): the prefill/decode matrix.
///
/// One engine, every chunk size, the same prompt. Each row is a measured wall-clock pass over the
/// prompt (host clock, one sync at the end — the number reported as `pp t/s`), after a warm-up pass
/// that also builds that chunk size's graph, so the table compares steady-state throughput and never
/// pays for a compile. `chunk 1` is the Phase 6/7 per-token loop, the baseline this phase is measured
/// against. `--tg N` appends the decode number for the same engine.
pub fn cmd_bench_pp(positional: &[String], opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let _ = positional;
    let model = crate::model::choose(
        opt_val,
        None,
        "sn bench pp --model <gguf> (--ids file | --golden id) [--len N] [--chunks a,b,c]",
    )?;
    let g = model.open()?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let base = if let Some(id) = opt_val("--golden") {
        read_expected(&expected_path(opt_val("--expected")), &id)?.prompt.clone()
    } else if let Some(path) = opt_val("--ids") {
        sn_hip::driver::read_ids(&path)?
    } else if let Some(list) = opt_val("-t").or_else(|| opt_val("--tokens")) {
        list.split(',').filter_map(|t| t.trim().parse::<u32>().ok()).collect()
    } else {
        return Err(Error::msg("sn bench pp needs --golden <id> or --ids <file>"));
    };
    if base.is_empty() {
        return Err(Error::msg("the prompt has no tokens"));
    }
    // A throughput measurement wants a long prompt; repeating a tokenised one keeps the token
    // distribution and the positions realistic without needing a tokenizer (that is Phase 10).
    let len: usize = opt_val("--len").and_then(|v| v.parse::<usize>().ok()).unwrap_or(base.len());
    let mut prompt = Vec::with_capacity(len);
    while prompt.len() < len {
        let take = (len - prompt.len()).min(base.len());
        prompt.extend_from_slice(&base[..take]);
    }
    let mut chunks: Vec<usize> = opt_val("--chunks")
        .unwrap_or("64,128,256,512,1024,2048".into())
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|c| *c >= 2)
        .collect();
    chunks.sort();
    chunks.dedup();
    let max_chunk = chunks.iter().copied().max().unwrap_or(0);
    let n_ctx: usize = opt_val("--ctx")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(len + 256)
        .max(len + 8);
    let kv = match opt_val("--kv") { Some(v) => KvKind::parse(&v)?, None => KvKind::F16 };
    let cfg = EngineCfg {
        n_ctx,
        n_seq: 1,
        n_snap: 1,
        kv,
        fusion: sn_hip::driver::launchable_fusion(),
        drop_classes: Vec::new(),
        drop_match: None,
        n_chunk: max_chunk,
        n_draft: 0,  // the Phase 8 prefill benches do not speculate
    };
    let mut eng = Engine::open(&g, &plan, &cfg)?;
    let mut out = String::new();
    out += &format!("{}\n", eng.substrate().dev.info);
    out += &format!(
        "prompt: {} tokens (repeated from a {}-token base), n_ctx {n_ctx}, KV {}, arenas sized for a {max_chunk}-token chunk\n",
        prompt.len(),
        base.len(),
        kv.name()
    );
    out += "\npp mode            chunks  tokens   wall s      t/s   top-1 after prompt\n";
    let mut rows: Vec<(String, usize, f64, u32)> = Vec::new();

    eng.reset(0)?;
    let t0 = std::time::Instant::now();
    for (p, &tok) in prompt.iter().enumerate() {
        eng.step(0, tok, p as u32)?;
    }
    let secs = t0.elapsed().as_secs_f64();
    rows.push(("per-token".to_string(), 1, secs, eng.sampled()?));

    for &c in &chunks {
        // Warm-up pass: builds the graphs for this chunk size (and its remainder) and loads the
        // code, so the measured pass measures the engine and not the compiler.
        eng.reset(0)?;
        eng.prefill(0, &prompt, c)?;
        eng.reset(0)?;
        let t1 = std::time::Instant::now();
        eng.prefill(0, &prompt, c)?;
        let s = t1.elapsed().as_secs_f64();
        rows.push((format!("chunk {c}"), c, s, eng.sampled()?));
    }
    let top1 = rows[0].3;
    for (mode, c, secs, top) in &rows {
        out += &format!(
            "{mode:<18} {c:>6} {:>7} {:>8.3} {:>7.1}   {top}{}\n",
            prompt.len(),
            secs,
            prompt.len() as f64 / secs,
            if *top == top1 { "" } else { "  <- differs from the per-token path" }
        );
    }
    let best = rows.last().cloned().ok_or_else(|| Error::msg("no chunk sizes to measure"))?;
    out += &format!(
        "\nbest: {} at {:.1} t/s; per-token baseline {:.1} t/s -> {:.1}x\n",
        best.0,
        prompt.len() as f64 / best.2,
        prompt.len() as f64 / rows[0].2,
        rows[0].2 / best.2
    );

    if let Some(n) = opt_val("--tg").and_then(|v| v.parse::<usize>().ok()).filter(|n| *n > 0) {
        let ms = eng.bench_replay(0, n)?;
        out += &format!(
            "\ntg: {} replays of a {}-launch program in {:.1} ms = {:.3} ms/token = {:.2} t/s\n",
            n,
            eng.ops_for(0),
            ms,
            ms / n as f64,
            n as f64 / (ms / 1e3)
        );
    }
    Ok(out)
}
