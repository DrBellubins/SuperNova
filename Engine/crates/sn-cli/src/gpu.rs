//! `sn gpu` and the Phase 4 bench/plan commands: the numbers Phase 4's gate is made of.
//!
//! Every subcommand prints the measurement and the gate verdict, so `Docs/bench.md` can quote it
//! without anyone retyping a figure.

use sn_core::error::Result;
use sn_core::gguf::Gguf;
use sn_core::plan::{Hyperparams, Plan};
use sn_hip::check::{self, Check};
use sn_hip::decode::{self, Bases, Fusion};
use sn_hip::{KernelRegistry, Substrate};

/// Parse `4-11`, `4`, or `4,5,6` into an execution list.
fn exec_range(spec: &str, plan: &Plan) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    let push = |a: usize, b: usize| -> Vec<usize> {
        (a..=b).filter(|&il| il < plan.n_exec() && plan.exec(il).mhc && plan.exec(il).mtp == 0).collect()
    };
    for part in spec.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            let a: usize = a.trim().parse().map_err(|_| sn_core::Error::msg(format!("bad range {part:?}")))?;
            let b: usize = b.trim().parse().map_err(|_| sn_core::Error::msg(format!("bad range {part:?}")))?;
            out.extend(push(a, b));
        } else if !part.is_empty() {
            let a: usize = part.parse().map_err(|_| sn_core::Error::msg(format!("bad execution {part:?}")))?;
            out.extend(push(a, a));
        }
    }
    if out.is_empty() {
        // The default: the first eight mHC executions, which is what `sn ref --limit-exec 12` dumps
        // cheaply, plus enough of the loop to see the two routes of each.
        let first = plan.hp.mhc_start;
        out.extend(push(first, first + 7));
    }
    Ok(out)
}

/// `sn gpu kernels`: every Phase 4 kernel against its scalar oracle.
pub fn cmd_kernels(opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let _ = opt_val;
    let mut sub = Substrate::open()?;
    let mut reg = KernelRegistry::new();
    for p in sn_hip::bench::image_paths() {
        reg.add_image(&sub.dev, &p)?;
    }
    let mut h = check::Harness::open(&mut sub, &mut reg)?;
    let checks = check::kernel_checks(&mut h)?;
    let mut out = format!("{}\n", sub.dev.info);
    out += "kernel vs sn_core::oracle (identical deterministic inputs)\n";
    out += &check::report(&checks);
    let _ = opt_val;
    Ok(out)
}

/// `sn gpu route`: the fused route and merge replayed on the reference's own stage dumps.
pub fn cmd_route(positional: &[String], opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let chosen = crate::model::choose(opt_val, positional.get(2).cloned(), "sn gpu route --model <gguf> --dump <dir> [--execs 4-11]")?;
    let model = chosen.path.clone();
    let dump = opt_val("--dump").ok_or_else(|| sn_core::Error::msg("sn gpu route needs --dump <stage-dump-dir>"))?;
    let g = Gguf::open(&model)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let execs = exec_range(&opt_val("--execs").unwrap_or_default(), &plan)?;

    let mut sub = Substrate::open()?;
    let mut reg = KernelRegistry::new();
    for p in sn_hip::bench::image_paths() {
        reg.add_image(&sub.dev, &p)?;
    }
    let mut h = check::Harness::open(&mut sub, &mut reg)?;
    let runs = check::route_vs_golden(&mut h, &g, &plan, &dump, &execs)?;

    let mut out = format!("{}\n", sub.dev.info);
    out += &format!("mHC route/merge replayed on Phase 2 stage dumps from {dump}\n");
    out += &format!("executions: {} ({})\n", execs.len(), execs.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(","));
    let mut all: Vec<Check> = Vec::new();
    for r in &runs {
        out += &format!("\n--- execution {} (block {}, {}) ---\n", r.exec, plan.exec(r.exec).tensor_block, if plan.exec(r.exec).recurrent { "GDN" } else { "full attention" });
        out += &check::report(&r.checks);
        all.extend(r.checks.iter().cloned());
    }
    let mix: Vec<&Check> = all.iter().filter(|c| c.name.ends_with(".mix")).collect();
    let worst_mix = mix.iter().map(|c| c.nmse).fold(0.0f64, f64::max);
    let worst_other = all.iter().filter(|c| !c.name.ends_with(".mix")).map(|c| c.nmse).fold(0.0f64, f64::max);
    let failing: Vec<&Check> = all.iter().filter(|c| !c.ok()).collect();
    out += &format!(
        "\nworst NMSE: mix {worst_mix:.3e} (gate 1e-6), every other stage {worst_other:.3e} (gate 1e-5)\nGATE: {}\n",
        if failing.is_empty() { "PASS" } else { "FAIL" }
    );
    for c in &failing {
        out += &format!("  {} NMSE {:.3e} > {:.0e}\n", c.name, c.nmse, c.gate);
    }
    Ok(out)
}

/// Read one Phase 2 stage dump (`forward.rs`'s text format: a `# stage …` header, then one value
/// per line).
fn read_stage(dir: &std::path::Path, stage: &str) -> Option<Vec<f32>> {
    let text = std::fs::read_to_string(dir.join(format!("{stage}.txt"))).ok()?;
    let mut v = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        v.push(l.parse::<f32>().ok()?);
    }
    Some(v)
}

/// The worst element-wise difference, for a failing stage (NMSE alone hides whether one value is
/// wrong or all of them are slightly wrong).
fn worst_diff(a: &[f32], b: &[f32]) -> (usize, f32, f32) {
    let mut w = 0usize;
    let mut wd = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        let d = (a[i] - b[i]).abs();
        if d > wd {
            wd = d;
            w = i;
        }
    }
    (w, a[w], b[w])
}

/// `sn gpu stages`: replay the decode program execution by execution and compare the arena with the
/// Phase 2 reference's own stage dumps. This is the bisect for "the forward is wrong": it names the
/// first execution whose output leaves the reference, instead of reporting one NMSE on the logits.
///
/// It compiles the program with `Fusion::RAW` on purpose: every step of §2 is then a separate
/// launch writing a separate buffer, so there is something to read back at every boundary.
pub fn cmd_stages(positional: &[String], opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    use sn_core::forward::{Dumper, RefModel};
    use sn_hip::decode::Fusion as Fus;
    use sn_hip::driver::{Engine, EngineCfg};

    let chosen = crate::model::choose(opt_val, positional.get(2).cloned(), "sn gpu stages --model <gguf> --golden <id> [--step 1]")?;
    let model = chosen.path.clone();
    let gid = opt_val("--golden").ok_or_else(|| sn_core::Error::msg("stages needs --golden <id> (a tokenised golden prompt)"))?;
    let step = opt_val("--step").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
    // `--deep N`: stop after execution N and compare every internal buffer that execution writes.
    let deep: Option<usize> = opt_val("--deep").and_then(|v| v.parse().ok());
    let g = Gguf::open(&model)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let e = crate::run::read_expected(&crate::run::expected_path(opt_val("--expected")), &gid)?;
    let prompt = e.prompt.clone();
    let ntok = step.min(prompt.len());

    // 1. the reference, over the same tokens, with every stage dumped.
    let dir = std::env::temp_dir().join(format!("sn-stages-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let allow: Vec<String> = ["embd", "l.", "l_out.", "gdn.", "attn.", "ffn.", "mhc.", "logits", "final_norm"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let mut rm = RefModel::new(&plan, &g)?;
    rm.set_kv_f16(true);
    rm.set_threads(8);
    let rl = rm.run(&prompt[..ntok], None, &Dumper::with_filter(Some(dir.clone()), &allow)?)?;

    // 2. the engine, same tokens, nothing fused, one execution at a time.
    let cfg = EngineCfg {
        n_ctx: (ntok + 8).next_power_of_two(),
        n_seq: 1,
        n_snap: 0,
        kv: sn_hip::cache::KvKind::F16,
        fusion: Fus::RAW,
        ..Default::default()
    };
    let mut eng = Engine::open(&g, &plan, &cfg)?;
    // Everything the loop needs from the compiled program, taken before the loop borrows `eng`
    // mutably: the execution boundaries, the label of each boundary's last op, and the op count.
    let ends: Vec<(usize, usize, String)> = {
        let spec = eng.program(0);
        spec.exec_ends
            .iter()
            .map(|&(il, end)| (il, end, spec.ops[end.saturating_sub(1)].label.clone()))
            .collect()
    };
    let nsched = eng.program(0).len();
    let nops = eng.ops_for(0);
    // `ProgramSpec::build` prepends the pinned-input copies, so a `spec.exec_ends` index is an index
    // into `spec.ops`, and the program the driver holds has `inputs.len()` nodes in front of it.
    let ibase = eng.program(0).inputs.len();
    let slots = eng.slots().clone();
    let n = plan.hp.n_embd;
    eng.stage(0, prompt[0], 0)?;

    let mut out = format!("{}\n{}\ngolden {gid}: comparing {} engine execution(s) against the Phase 2 reference at token {ntok}\n", sub_info(&eng), chosen.banner(&g), nops);
    out += &format!("reference stage dumps: {}\n\n", dir.display());
    out += &format!("program: {} scheduled nodes = {} launches; spec: {} ops + {} pinned copies; last execution ends at spec op {}\n", nops, eng.ops_for(0), nsched, ibase, ends.last().map(|e| e.1).unwrap_or(0));
    out += "  il blk kind  hidden a/b or cur         ffn branch            last op\n";
    let mut prev = 0usize;
    let mut first_bad: Option<usize> = None;
    for entry in &ends {
        let il = entry.0;
        let end = entry.1;
        let last = &entry.2;
        // The first range starts at 0 so the pinned-input nodes run once; after that only the
        // execution's own ops are added to the stream.
        eng.launch_ops(0, if prev == 0 { 0 } else { prev + ibase }, (end + ibase).min(nops))?;
        prev = end;
        let ex = *plan.exec(il);
        let kind = if ex.mtp != 0 { "mtp" } else if ex.recurrent { "gdn" } else { "attn" };
        // Inside the mHC range the state of the trunk is the two streams; outside it, `cur`.
        let (stage, got) = if ex.mhc {
            (format!("mhc.{il}.a"), eng.read_f32(slots.a, n)?)
        } else {
            (format!("l_out.{il}"), eng.read_f32(slots.cur, n)?)
        };
        let want = read_stage(&dir, &stage);
        let (hn, hd) = match &want {
            Some(w) => (sn_core::oracle::nmse(&got, w), worst_diff(&got, w)),
            None => (f64::NAN, (0, 0.0, 0.0)),
        };
        let bn = if ex.mtp != 0 { "-".to_string() } else {
            // At the boundary the `branch` slot holds the FFN's output (every branch shares it).
            let stage = format!("ffn.{il}.branch");
            let got = eng.read_f32(slots.branch, n)?;
            match read_stage(&dir, &stage) {
                Some(w) => format!("{:>9.3e}", sn_core::oracle::nmse(&got, &w)),
                None => "     n/a".to_string(),
            }
        };
        if hn > 1e-3 && first_bad.is_none() {
            first_bad = Some(il);
        }
        out += &format!(
            "{:>4} {:>3} {:<5} {:>9.3e} {:>7} {:>9} {}\n",
            il,
            ex.tensor_block,
            kind,
            hn,
            if want.is_some() { "" } else { "MISSING" },
            bn,
            last,
        );
        if want.is_none() {
            out += &format!("       (no {} in the dump)\n", stage);
        } else if hn > 1e-3 {
            out += &format!("       worst element index {w}, engine {eg}, reference {rf} (reference stage {stage})\n", w = hd.0, eg = hd.1, rf = hd.2);
        }
        if deep == Some(il) {
            out += &format!("\ndeep comparison for execution {il} (block {})\n", plan.exec(il).tensor_block);
            out += &stage_deep(&mut eng, &plan, &dir, il, &slots)?;
            break;
        }
    }
    // The head: the ops after the last execution (final norm + output projection).
    eng.launch_ops(0, (prev + ibase).min(nops), nops)?;
    let got = eng.read_f32(slots.head, plan.hp.vocab)?;
    let nm = sn_core::oracle::nmse(&got, &rl);
    out += &format!(
        "\nlogits: NMSE {nm:.3e}  engine top-1 {}  reference top-1 {}  fork top-1 {}\n",
        sn_hip::driver::argmax_of(&got),
        sn_hip::driver::argmax_of(&rl),
        e.top1
    );
    // The stage dumps are hundreds of MB (the GDN state is 0.5 M values per execution); they are a
    // scratch artifact, not an output of the command.
    let _ = std::fs::remove_dir_all(&dir);
    match first_bad {
        Some(il) => out += &format!("\nfirst execution that leaves the reference: {il} (block {})\n", plan.exec(il).tensor_block),
        None => out += "\nno execution diverged beyond 1e-3\n",
    }
    Ok(out)
}

fn sub_info(eng: &sn_hip::driver::Engine) -> String {
    eng.substrate().dev.info.to_string()
}

/// Every internal buffer one execution writes, against the reference's stage dump for it. This is
/// the level where a wrong GDN argument order (q vs k, tap order in the conv, the z offset) shows
/// up as one line instead of as "the logits are wrong".
fn stage_deep(
    eng: &mut sn_hip::driver::Engine,
    plan: &Plan,
    dir: &std::path::Path,
    il: usize,
    slots: &sn_hip::decode::Slots,
) -> Result<String> {
    let dm = &plan.hp.dims;
    let n = plan.hp.n_embd;
    let ex = *plan.exec(il);
    let mut out = String::new();
    let cmp = |s: &mut String, stage: &str, got: &[f32]| {
        match read_stage(dir, stage) {
            Some(w) => {
                let nm = sn_core::oracle::nmse(got, &w);
                let wd = worst_diff(got, &w);
                *s += &format!(
                    "  {:<18} NMSE {:>9.3e}  worst idx {:>5}  engine {:>13.6}  reference {:>13.6}\n",
                    stage, nm, wd.0, wd.1, wd.2
                );
            }
            None => *s += &format!("  {:<18} (not dumped)\n", stage),
        }
    };
    let h = eng.read_f32(slots.h, n)?;
    // Whichever `h` the execution leaves in the slot: outside the mHC range that is the
    // post-attention norm (`l.<il>.h2`), because the same slot is reused for both halves.
    cmp(&mut out, &format!("l.{il}.h2"), &h);
    cmp(&mut out, &format!("l.{il}.h"), &h);
    if ex.recurrent {
        let z = eng.read_f32(slots.qkvz + dm.qkv_width * 4, dm.n_v_heads * dm.d_v)?;
        cmp(&mut out, &format!("gdn.{il}.z"), &z);
        let conv = eng.read_f32(slots.conv_out, dm.qkv_width)?;
        let qk = dm.n_k_heads * dm.d_k;
        cmp(&mut out, &format!("gdn.{il}.q_t"), &conv[..qk]);
        cmp(&mut out, &format!("gdn.{il}.k_t"), &conv[qk..2 * qk]);
        cmp(&mut out, &format!("gdn.{il}.v_t"), &conv[2 * qk..]);
        let (st, _) = eng.gdn_regions(il, 0)?;
        let state = eng.read_cache_f32(st, dm.n_v_heads * dm.d_v * dm.d_k)?;
        cmp(&mut out, &format!("gdn.{il}.state"), &state);
        let br = eng.read_f32(slots.branch, n)?;
        cmp(&mut out, &format!("gdn.{il}.branch"), &br);
    } else {
        let ao = eng.read_f32(slots.attn_out, dm.n_q)?;
        cmp(&mut out, &format!("attn.{il}.out"), &ao);
        let br = eng.read_f32(slots.branch, n)?;
        cmp(&mut out, &format!("attn.{il}.branch"), &br);
    }
    // `branch` is the slot every branch writes, so at the boundary it holds the FFN's output.
    let br = eng.read_f32(slots.branch, n)?;
    cmp(&mut out, &format!("ffn.{il}.branch"), &br);
    let cur = eng.read_f32(slots.cur, n)?;
    cmp(&mut out, &format!("l_out.{il}"), &cur);
    Ok(out)
}

/// `sn gpu gemm` / `sn bench gemm`: the Phase 5 matmul surface.
///
/// One command does both halves because they share the only expensive setup - copying the
/// checkpoint's own weight bytes into a device slab, so the numbers are the model's shapes and the
/// model's quantisation mix rather than a fixture's. `sn gpu gemm` is the correctness gate alone
/// (what a test runs); `sn bench gemm` additionally measures the device references (read
/// bandwidth, f32-FMA peak, WMMA peak), sweeps every legal `warps_per_row` for every shape, and
/// times the prefill GEMM - the two Phase 5 gates and the auto-pick evidence in one run.
pub fn cmd_gemm(
    opt_val: &impl Fn(&str) -> Option<String>,
    bench: bool,
    roles_only: bool,
) -> Result<String> {
    let num = |name: &str, d: usize| -> Result<usize> {
        match opt_val(name) {
            None => Ok(d),
            Some(v) => v.parse::<usize>().map_err(|e| sn_core::Error::msg(format!("{name}: {e}"))),
        }
    };
    let chosen = crate::model::choose(opt_val, None, "sn gpu gemm --model <gguf>")?;
    let path = chosen.path.clone();
    let g = Gguf::open(&path)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let sub = Substrate::open()?;
    let mut reg = KernelRegistry::new();
    for p in sn_hip::bench::image_paths() {
        reg.add_image(&sub.dev, &p)?;
    }
    let n5 = sn_hip::gemm::register_phase5(&sub.dev, &mut reg)?;
    let p5 = sn_hip::gemm::Phase5::resolve(&reg)?;

    let shapes = sn_hip::gemm::model_shapes(&g, &plan)?;
    let roles = shapes.iter().filter(|s| !s.variant).count();
    let mut out = format!(
        "{}\n{}\nplan: {} blocks, n_embd = {}\n{} Phase 5 kernels registered\n{} GEMM roles in the model ({} entries: a role that uses two quant classes is gated in both)\n",
        sub.dev.info,
        chosen.banner(&g),
        plan.n_layer,
        plan.hp.n_embd,
        n5,
        roles,
        shapes.len()
    );
    let mut tok_bytes = 0usize;
    for s in &shapes {
        out += &format!(
            "  {:<26} {:>13} {:>6} {:>12} B x{:>2} = {:>12} B/token{}\n",
            s.role,
            s.key(),
            s.type_name,
            s.bytes,
            s.visits,
            s.bytes_per_token(),
            if s.variant { "  (variant)" } else { "" }
        );
        tok_bytes += s.bytes_per_token();
    }
    out += &format!("  weight bytes per decoded token (these shapes): {tok_bytes}\n");

    if roles_only {
        // The resolution half of the gate, with no launches: an AWQ image has no kernels yet
        // (awq-plan phase D), and a role table that resolves all 13 roles is still a real result.
        let want = sn_hip::gemm::MATMUL_ROLES.len();
        let got = sn_hip::gemm::MATMUL_ROLES
            .iter()
            .filter(|r| shapes.iter().any(|s| s.role == **r))
            .count();
        out += &format!(
            "resolved {got} of {want} MATMUL_ROLES ({} shape entries, {roles} primaries)\n",
            shapes.len()
        );
        for r in sn_hip::gemm::MATMUL_ROLES.iter() {
            if !shapes.iter().any(|s| s.role == *r) {
                out += &format!("  UNRESOLVED {r}\n");
            }
        }
        return Ok(out);
    }

    let tmax = num("--gemm-max-t", 512)?;
    // Enough for a T = tmax activation and output of the widest model shape, and at least 256 MB so
    // the read-bandwidth reference runs over something far bigger than the 32 MB L2 (`--read-mb`
    // lowers it; `measure_machine` clamps to what is actually allocated).
    let scratch = (2 * tmax * 12288 * 4).max(256 << 20);
    let weight_bytes: usize = shapes.iter().map(|s| s.bytes).sum();
    out += &format!("\nuploading {weight_bytes} B of the model's own weights, {scratch} B scratch ...\n");
    let t = sn_hip::program::Timer::new(&sub.dev)?;
    t.begin(&sub.dev, sub.stream)?;
    let mut ws = sn_hip::gemm::upload_shapes(&g, &sub.dev, &shapes, scratch)?;
    out += &format!("  uploaded in {:.2} s\n", t.end_ms(&sub.dev, sub.stream)? / 1e3);

    let d1 = reg.find("dbg_q4k_lane", &[], sn_hip::kernels::DType::Any).cloned();
    let d2 = reg.find("dbg_args", &[], sn_hip::kernels::DType::Any).cloned();
    let mut checks = sn_hip::gemm::gemm_checks(&p5, &g, &mut ws, &shapes, &plan, &sub.dev, sub.stream, d1.as_ref(), d2.as_ref())?;
    // The f32 kernels are gated too, against a synthetic matrix: this checkpoint has no f32 2-D
    // weights, and an untested kernel is a worse answer than a synthetic test.
    checks.extend(sn_hip::gemm::f32_checks(&p5, &mut ws, &sub.dev, sub.stream, &plan)?);
    checks.extend(sn_hip::gemm::pair_checks(&p5, &g, &mut ws, &shapes, &plan, &sub.dev, sub.stream)?);
    // Phase 9: the row GEMV checks. The second claim in `gemm::rows_checks` is what the speculative
    // gate rests on - that a verify step's matmul is bit-identical to the decode GEMV's - so it
    // belongs in the same table as the pair checks, not in a separate tool.
    if opt_val("--rows").is_some() {
        let tr: Vec<usize> = match opt_val("--rows") {
            Some(v) if !v.is_empty() && v != "1" => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
            // 1 is the bit-identity claim, 2 the Phase 9 shape, 8 the ceiling: an instantiation that
            // only exists at the ceiling is the one that silently does nothing when it is wrong.
            _ => vec![1, 2, 4, 8],
        };
        if let Some(bad) = tr.iter().find(|t| **t > sn_hip::gemm::MAX_ROW_GEMV_ROWS) {
            return Err(sn_core::Error::msg(format!(
                "--rows {bad} exceeds the row GEMVs' ceiling ({} token rows, gemm::MAX_ROW_GEMV_ROWS = SN_ROWS_MAX in phase5.hip)",
                sn_hip::gemm::MAX_ROW_GEMV_ROWS
            )));
        }
        checks.extend(sn_hip::gemm::rows_checks(&p5, &g, &mut ws, &shapes, &plan, &sub.dev, sub.stream, &tr)?);
        out += "\nrow GEMV checks (Phase 9): T token rows in one weight pass, against the scalar oracle\nand bit-for-bit against the single-row GEMV\n";
    } else {
        out += "\ncorrectness against sn_core::dq (the reference Phase 2 matched GGML's C with), same bytes\n";
    }
    out += &check::report(&checks);
    let fails = checks.iter().filter(|c| !c.ok()).count();
    if !bench {
        return Ok(format!("{out}\n{} checks, {fails} failing\n", checks.len()));
    }

    let reps = num("--reps", 20)?.max(1);
    let trials = num("--trials", 3)?.max(1);
    let read_bytes = num("--read-mb", 256)?.max(16) << 20;
    let ts: Vec<usize> = match opt_val("--gemm-t") {
        Some(v) => v.split(',').filter_map(|x| x.trim().parse::<usize>().ok()).filter(|x| *x > 0).collect(),
        None => vec![8, 64, 256, 512],
    };
    let machine = sn_hip::gemm::measure_machine(&p5, &sub.dev, sub.stream, &ws.scratch, read_bytes)?;
    let rows = sn_hip::gemm::gemv_sweep(&p5, &sub.dev, sub.stream, &mut ws, &shapes, &plan, reps, trials)?;
    let gemms = sn_hip::gemm::gemm_table(&p5, &sub.dev, sub.stream, &mut ws, &shapes, &ts, reps, trials, &machine)?;
    out += "\n";
    out += &sn_hip::gemm::gemm_report(&rows, &gemms, &machine, &[]);
    // `--verify-sweep`: the Phase 9 measurement that decides whether speculation can pay at all -
    // one weight pass with T token rows against T separate single-row passes. A ratio near 1.0 means
    // a candidate token is nearly free; near T means speculation can never win.
    if opt_val("--verify-sweep").is_some() {
        let vt: Vec<usize> = match opt_val("--verify-t") {
            Some(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
            // How the cost of a token row grows with the draft length is the whole Phase 9
            // throughput question, so the sweep runs to the ceiling the row GEMVs support.
            None => vec![1, 2, 4, 8],
        };
        if let Some(bad) = vt.iter().find(|t| **t > sn_hip::gemm::MAX_ROW_GEMV_ROWS) {
            return Err(sn_core::Error::msg(format!(
                "--verify-t {bad} exceeds the row GEMVs' ceiling ({} token rows)",
                sn_hip::gemm::MAX_ROW_GEMV_ROWS
            )));
        }
        let vs = sn_hip::gemm::verify_sweep(&p5, &sub.dev, sub.stream, &mut ws, &shapes, reps, trials, &vt)?;
        out += "\nverify sweep (one weight pass, T token rows) vs T separate decode GEMVs\n";
        out += &format!("  {:<34} {:>4} {:>10} {:>9} {:>12} {:>9}\n", "role", "T", "rows ms", "GB/s", "T x rows(T=1)", "cost ratio");
        for (role, _dt, t, ms, gb, t_one) in &vs {
            out += &format!(
                "  {:<34} {:>4} {:>10.4} {:>9.1} {:>12.4} {:>9.2}\n",
                role,
                t,
                ms,
                gb,
                t_one,
                if *t_one > 0.0 { *ms / *t_one } else { 0.0 }
            );
        }
        out += "  (cost ratio < 1.0 means the token rows share the weight pass; the design plan's §5\n   premise is that a verify step is nearly free, and it holds for the FFN roles at 1.04)\n";
    }
    Ok(format!("{out}\ncorrectness: {} checks, {fails} failing\n", checks.len()))
}

/// `sn gpu dq`: the encoding gate of `Docs/awq-plan.md` 12C. For every role's representative
/// tensor, dequantise a few rows **on the device** (`sn_dq_q4_ag`, the scalar oracle in the kernel
/// image, or a byte round trip for the unquantised types) and compare them bit for bit with
/// `sn-core::dq` reading the file's own bytes. No kernel arithmetic is involved, so a failure
/// localises to the encoding, the row stride, or the upload — which is everything phase D's fast
/// kernels would otherwise be blamed for. `--samples <file>` writes the exact `(tensor, row)` list
/// it read, which is what `Tools/awq-kernel-check.py` feeds to `Tools/awq_ref.py` so the two halves
/// of the gate cover the same tensors.
pub fn cmd_dq(opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let chosen = crate::model::choose(opt_val, None, "sn gpu dq --model <gguf> [--rows N]")?;
    let path = chosen.path.clone();
    let rows = match opt_val("--rows") {
        None => sn_hip::gemm::DQ_ROWS_DEFAULT,
        Some(v) => v.parse::<usize>().map_err(|e| sn_core::Error::msg(format!("--rows: {e}")))?,
    };
    let g = Gguf::open(&path)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let sub = Substrate::open()?;
    let mut reg = KernelRegistry::new();
    for p in sn_hip::bench::image_paths() {
        reg.add_image(&sub.dev, &p)?;
    }
    sn_hip::gemm::register_phase5(&sub.dev, &mut reg)?;
    let p5 = sn_hip::gemm::Phase5::resolve(&reg)?;
    let shapes = sn_hip::gemm::model_shapes(&g, &plan)?;
    let prim = shapes.iter().filter(|s| !s.variant).count();
    let weight_bytes: usize = shapes.iter().map(|s| s.bytes).sum();
    let mut out = format!(
        "{}\n{}\n{} shape entries ({prim} primaries), {weight_bytes} B of representative weights\n",
        sub.dev.info,
        chosen.banner(&g),
        shapes.len()
    );
    let t = sn_hip::program::Timer::new(&sub.dev)?;
    t.begin(&sub.dev, sub.stream)?;
    let mut ws = sn_hip::gemm::upload_shapes(&g, &sub.dev, &shapes, 64 << 20)?;
    out += &format!("uploaded the representatives in {:.2} s\n\n", t.end_ms(&sub.dev, sub.stream)? / 1e3);
    let rep = sn_hip::gemm::dq_checks(&p5, &g, &mut ws, &shapes, &sub.dev, sub.stream, rows)?;

    out += "device (scalar kernel, or a byte round trip for the unquantised types) vs sn_core::dq\n";
    out += "on the file's own bytes — the gate is equality of the 32-bit patterns, not a tolerance\n";
    out += &format!("  {:<7} {:<44} {:>7} {:>7} {:>6} {:>11}  {}\n", "verdict", "tensor", "row", "values", "nbad", "max diff", "via");
    for r in &rep.rows {
        out += &format!(
            "  {:<7} {:<44} {:>7} {:>7} {:>6} {:>11.3e}  {}\n",
            if r.via == "not covered" { "skip" } else if r.nbad == 0 { "exact" } else { "DIFF" },
            r.tensor,
            r.row,
            r.values,
            r.nbad,
            r.max_abs,
            r.via
        );
    }
    let roles = rep.roles();
    out += &format!("\nroles covered: {}\n", roles.len());
    for (role, n, vals, bad) in &roles {
        out += &format!("  {role:<40} {n:>3} rows  {vals:>9} values  {bad} mismatched\n");
    }
    let failing = rep.failing();
    if rep.values() == 0 {
        out += "\nnothing was covered: this file has no `q4_ag128` (and no f32) matmul role, so there is\nno encoding here for the device to be checked against. On a Q4_K/Q6_K GGUF the equivalent\ngate is `sn gpu gemm`; on an AWQ image (`sn convert hf`) this command is the phase C gate.\n";
    }
    out += &format!(
        "\n{} rows, {} values, {} roles, {} failing\nGATE 12C (device == host oracle, bit for bit): {}\n",
        rep.rows.len(),
        rep.values(),
        roles.len(),
        failing.len(),
        if rep.values() == 0 {
            "n/a (nothing covered)"
        } else if failing.is_empty() {
            "PASS"
        } else {
            "FAIL"
        }
    );
    for r in failing.iter().take(20) {
        out += &format!("  {} row {}: {nbad} of {} values differ ({via})\n", r.tensor, r.row, r.values, nbad = r.nbad, via = r.via);
    }
    if let Some(f) = opt_val("--samples") {
        let body: String = rep
            .rows
            .iter()
            .filter(|r| r.via != "not covered")
            .map(|r| format!("{}\t{}\n", r.tensor, r.row))
            .collect();
        std::fs::write(&f, body).map_err(|e| sn_core::Error::msg(format!("--samples {f}: {e}")))?;
        out += &format!("sample list written to {f} (for Tools/awq_ref.py --sample-file)\n");
    }
    Ok(out)
}

/// `sn bench fusion`: the fused route against the fork's node sequence.
pub fn cmd_fusion(opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let num = |name: &str, d: usize| -> Result<usize> {
        match opt_val(name) {
            None => Ok(d),
            Some(v) => v.parse::<usize>().map_err(|e| sn_core::Error::msg(format!("{name}: {e}"))),
        }
    };
    let reps = num("--reps", 50)?;
    let default_sweeps = plan_sweeps(opt_val("--model").or_else(crate::model::implicit).as_deref())?;
    let sweeps = num("--sweeps", default_sweeps)?;
    let trials = num("--trials", 5)?;
    let mut sub = Substrate::open()?;
    let mut reg = KernelRegistry::new();
    for p in sn_hip::bench::image_paths() {
        reg.add_image(&sub.dev, &p)?;
    }
    let mut h = check::Harness::open(&mut sub, &mut reg)?;
    let gate = check::fusion_gate(&mut h, sweeps, reps, trials)?;
    let mut out = format!("{}\n", sub.dev.info);
    out += &gate.report();
    let failed: Vec<_> = gate.passes().into_iter().filter(|(_, ok, _, gating)| *gating && !*ok).collect();
    out += if failed.is_empty() { "GATE: PASS\n" } else { "GATE: FAIL\n" };
    Ok(out)
}

/// `mhc.iterations` from the checkpoint when a model is given, else the value this checkpoint uses.
fn plan_sweeps(model: Option<&str>) -> Result<usize> {
    match model {
        Some(m) => {
            let g = Gguf::open(m)?;
            Ok(Hyperparams::from_gguf(&g)?.mhc_iters)
        }
        None => Ok(20),
    }
}

/// `sn hip ops --model <gguf> [--fused]`: the decode step's op count, by class and by fusion.
pub fn cmd_ops(
    positional: &[String],
    opt_val: &dyn Fn(&str) -> Option<String>,
    flag: &dyn Fn(&str) -> bool,
) -> Result<String> {
    let chosen = crate::model::choose(opt_val, positional.get(2).cloned(), "sn hip ops --model <gguf> [--fused] [--ladder]")?;
    let model = chosen.path.clone();
    let g = Gguf::open(&model)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let n_ctx = opt_val("--ctx").and_then(|v| v.parse::<usize>().ok()).unwrap_or(8192);

    let mut act = sn_hip::arena::Arena::new("decode-activations");
    let (slots, bytes) = decode::Slots::reserve(&mut act, &plan, n_ctx)?;
    act.freeze();
    let bases = Bases { activations: 0x1_0000_0000, weights: 0x8_0000_0000, ..Default::default() }; // illustrative, never launched
    let resolve = |name: &str| -> sn_core::Result<(u64, String)> {
        let t = g.tensor(name)?;
        Ok((t.offset, sn_core::qtypes::name(t.ty).to_string()))
    };

    let mut out = format!("{}: {} executions ({} in the trunk), arena {}\n", g.path.display(), plan.n_exec(), trunk(&plan), sn_hip::human(bytes));
    let fused = flag("--fused");
    let ladder = flag("--ladder");
    if ladder {
        // The fusion ladder: each row turns one more §6 P2 fusion on, so the count is attributable.
        let presets: [(&str, Fusion); 8] = [
            ("raw (one kernel per step of §2)", Fusion::RAW),
            ("+ norm -> gemv", Fusion { norm_into_gemv: true, ..Fusion::RAW }),
            ("+ silu -> gemv", Fusion { norm_into_gemv: true, silu_into_gemv: true, ..Fusion::RAW }),
            ("+ multi-gemv pair (gate+up)", Fusion { norm_into_gemv: true, silu_into_gemv: true, multi_gemv: true, ..Fusion::RAW }),
            ("+ multi-gemv triple (qkv)", Fusion { norm_into_gemv: true, silu_into_gemv: true, multi_gemv: true, multi_qkv: true, ..Fusion::RAW }),
            ("+ rope -> gemv", Fusion { norm_into_gemv: true, silu_into_gemv: true, multi_gemv: true, multi_qkv: true, rope_into_gemv: true, ..Fusion::RAW }),
            ("+ gate -> gemv", Fusion { norm_into_gemv: true, silu_into_gemv: true, multi_gemv: true, multi_qkv: true, rope_into_gemv: true, gate_into_gemv: true, ..Fusion::RAW }),
            ("+ route+merge (= P2 target)", Fusion::FUSED),
        ];
        let mut prev: Option<usize> = None;
        for (label, f) in presets {
            let spec = decode::compile(&plan, &slots, bases, bytes, f, &resolve)?;
            let delta = prev.map(|p| spec.len() as i64 - p as i64);
            out += &format!("{label}: {:>5} launches ({:>4} launchable today)", spec.len(), spec.launchable());
            if let Some(dd) = delta {
                out += &format!("  {dd:+}");
            }
            out += "\n";
            prev = Some(spec.len());
        }
        return Ok(out);
    }
    let f = if fused { Fusion::FUSED } else { Fusion::RAW };
    let spec = decode::compile(&plan, &slots, bases, bytes, f, &resolve)?;
    out += &format!("\nfusion: {:?}\n", f.flags().iter().filter(|(_, on)| *on).map(|(n, _)| *n).collect::<Vec<_>>());
    out += &spec.report();
    if flag("--print") {
        for o in spec.ops.iter().take(80) {
            out += &format!("  {:<44} {:<20} {}\n", o.label, o.kernel, if o.pending { "pending" } else { "ok" });
        }
        if spec.ops.len() > 80 {
            out += &format!("  ... {} more\n", spec.ops.len() - 80);
        }
    }
    Ok(out)
}

fn trunk(plan: &Plan) -> usize {
    (0..plan.n_exec()).filter(|&il| plan.exec(il).mtp == 0).count()
}

/// `sn gpu phase6`: every Phase 6 kernel against its scalar oracle, on the checkpoint's geometry.
pub fn cmd_phase6(opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let chosen = crate::model::choose(opt_val, None, "sn gpu phase6 --model <gguf>")?;
    let path = chosen.path.clone();
    let g = Gguf::open(&path)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let mut sub = Substrate::open()?;
    let mut reg = KernelRegistry::new();
    for p in sn_hip::bench::image_paths() {
        reg.add_image(&sub.dev, &p)?;
    }
    let n4 = sn_hip::ops::register_phase4(&sub.dev, &mut reg)?;
    let n5 = sn_hip::gemm::register_phase5(&sub.dev, &mut reg)?;
    let n6 = sn_hip::phase6::register_phase6(&sub.dev, &mut reg)?;
    let p6 = sn_hip::phase6::Phase6::resolve(&reg)?;
    let mut h = check::Harness::open(&mut sub, &mut reg)?;
    let checks = sn_hip::phase6::phase6_checks(&p6, &mut h, &plan.hp.dims, plan.hp.d_conv, plan.hp.rms_eps)?;
    let failing: Vec<&Check> = checks.iter().filter(|c| !c.ok()).collect();
    let mut out = format!("{}\n", sub.dev.info);
    out += &format!("{}\n{} Phase 4 + {} Phase 5 + {} Phase 6 kernels registered\n", chosen.banner(&g), n4, n5, n6);
    out += "Phase 6 kernels vs sn_core::oracle (deterministic inputs, real geometry)\n";
    out += &check::report(&checks);
    out += &format!("\nGATE: {} ({} checks, {} failing)\n", if failing.is_empty() { "PASS" } else { "FAIL" }, checks.len(), failing.len());
    for c in &failing {
        out += &format!("  {} NMSE {:.3e} > {:.0e}\n", c.name, c.nmse, c.gate);
    }
    Ok(out)
}

/// `sn gpu prefill`: every Phase 8 chunk kernel against its scalar oracle, on the real model's
/// geometry. Same shape as `sn gpu phase6` (deterministic inputs, `sn_core::oracle` expectations),
/// plus the checks that compare a batched kernel against the *decode* kernel it replaces: with
/// ~1e3-magnitude random vectors a softmax is peaked enough that an oracle comparison in f32 is
/// ill-conditioned, and "bit-identical to the kernel Phase 6 proves" is the stronger statement.
pub fn cmd_prefill(opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let chosen = crate::model::choose(opt_val, None, "sn gpu prefill --model <gguf>")?;
    let path = chosen.path.clone();
    let g = Gguf::open(&path)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let mut sub = Substrate::open()?;
    let mut reg = KernelRegistry::new();
    for p in sn_hip::bench::image_paths() {
        reg.add_image(&sub.dev, &p)?;
    }
    let _ = sn_hip::ops::register_phase4(&sub.dev, &mut reg)?;
    let _ = sn_hip::gemm::register_phase5(&sub.dev, &mut reg)?;
    let _ = sn_hip::phase6::register_phase6(&sub.dev, &mut reg)?;
    let p6 = sn_hip::phase6::Phase6::resolve(&reg)?;
    let _ = sn_hip::prefill::register_phase8(&sub.dev, &mut reg)?;
    let k8 = sn_hip::prefill::ChunkKernels::resolve(&reg)?;
    let mut h = check::Harness::open(&mut sub, &mut reg)?;
    let checks = sn_hip::prefill::chunk_checks(
        &k8,
        &p6,
        &mut h,
        &plan.hp.dims,
        plan.hp.d_conv,
        plan.hp.rms_eps,
    )?;
    let failing: Vec<&Check> = checks.iter().filter(|c| !c.ok()).collect();
    let mut out = format!("{}\n", sub.dev.info);
    out += &format!("{}\n{} Phase 8 kernels resolved\n", chosen.banner(&g), sn_hip::prefill::PHASE8_SPECS.len());
    out += "Phase 8 chunk kernels vs sn_core::oracle and vs the decode kernels they replace\n";
    out += &check::report(&checks);
    out += &format!("\nGATE: {} ({} checks, {} failing)\n", if failing.is_empty() { "PASS" } else { "FAIL" }, checks.len(), failing.len());
    for c in &failing {
        out += &format!("  {} NMSE {:.3e} > {:.0e}\n", c.name, c.nmse, c.gate);
    }
    Ok(out)
}

/// `sn gpu pfstages`: run the chunked program up to each execution boundary and compare its rows
/// against the per-token path truncated to the same boundary. Both paths have then executed the same
/// set of executions over the same tokens, so the first boundary that disagrees names the execution
/// where the chunked program left the reference's path, and the per-row split says whether it is a
/// within-row stride (row 0 wrong) or a token stride (row 0 right, later rows wrong). The Phase 8
/// twin of `sn gpu stages`, which does this for the decode program against the Phase 2 stage dumps.
pub fn cmd_pfstages(positional: &[String], opt_val: &dyn Fn(&str) -> Option<String>) -> Result<String> {
    let _ = positional;
    let dump_at = opt_val("--dump-at").and_then(|v| v.parse::<usize>().ok());
    let chosen = crate::model::choose(opt_val, None, "sn gpu pfstages --model <gguf> --ids <file>")?;
    let path = chosen.path.clone();
    let g = Gguf::open(&path)?;
    let plan = Plan::build(Hyperparams::from_gguf(&g)?)?;
    let prompt = sn_hip::driver::read_ids(&opt_val("--ids").ok_or_else(|| sn_core::Error::msg("pfstages needs --ids <file>"))?)?;
    let t: usize = opt_val("--chunk").and_then(|v| v.parse().ok()).unwrap_or(prompt.len());
    let t = t.min(prompt.len());
    // `--verify`: compare the **Phase 9 verify program** (t = n_draft + 1 rows, the row GEMVs, a GDN
    // snapshot per boundary, one argmax per row) against the per-token path instead of the plain
    // chunk program. Same trunk walk, so the execution boundaries line up; the only differences are
    // the Phase 9 options, which is what makes a diverging boundary name one of them.
    let verify = opt_val("--verify").is_some();
    let cfg = sn_hip::driver::EngineCfg {
        n_ctx: opt_val("--ctx").and_then(|v| v.parse().ok()).unwrap_or(1024),
        n_seq: 1,
        n_snap: 1,
        kv: match opt_val("--kv").as_deref() {
            Some("q8_0") => sn_hip::cache::KvKind::Q8_0,
            _ => sn_hip::cache::KvKind::F16,
        },
        fusion: sn_hip::driver::launchable_fusion(),
        drop_classes: Vec::new(),
        drop_match: None,
        n_chunk: t,
        n_draft: if verify { t.saturating_sub(1) } else { 0 },
    };
    let mut eng = sn_hip::driver::Engine::open(&g, &plan, &cfg)?;
    // `--prefix N`: put N tokens in the cache first and run the chunk at positions N..N+t. That is
    // the Phase 9 verify program's real situation - during speculative decoding the trunk KV is
    // never empty - and a cold-start chunk is a different case in every position- and length-dependent
    // kernel, so a bug that only shows up behind a prefix is otherwise invisible here.
    let pfx: usize = opt_val("--prefix").and_then(|v| v.parse().ok()).unwrap_or(0).min(prompt.len().saturating_sub(1));
    let head = prompt.clone();
    let toks: Vec<u32> = prompt[pfx..(pfx + t).min(prompt.len())].to_vec();
    let t = toks.len();
    let prep = |eng: &mut sn_hip::driver::Engine| -> Result<()> {
        eng.reset(0)?;
        if pfx > 0 {
            eng.prefill(0, &head[..pfx], pfx)?;
        }
        Ok(())
    };
    let ends = if verify { eng.verify_exec_ends(0, t)? } else { eng.prefill_exec_ends(0, t)? };
    // Both programs' `exec_ends` index program *nodes* (the pinned H2D inputs are nodes), which is
    // what `launch_range` takes. The two programs have different op counts per execution - a chunk
    // launches once per weight instead of once per token - so the only meaningful shared boundary is
    // "after execution il", and each path stops at its own end for it.
    let de_ends = eng.program(0).exec_ends.clone();
    let mut rows: Vec<(usize, usize, usize)> = Vec::new();
    for (il, e) in ends.iter() {
        let de = de_ends.iter().find(|(l, _)| l == il).map(|(_, x)| *x).unwrap_or(0);
        rows.push((*il, *e, de));
    }
    let d = plan.hp.n_embd;
    let mut out = format!("{}\nchunk of {t} tokens, {} execution boundaries\n", eng.substrate().dev.info, rows.len());
    // `--stop A --stop-de B`: one hand-picked pair of op ranges, for bisecting *inside* an execution
    // once the boundary above has named it. The two programs' op indices are found by reading the
    // `--dump-at` listing and pairing the ops by label.
    if let (Some(a), Some(b)) = (opt_val("--stop").and_then(|v| v.parse().ok()), opt_val("--stop-de").and_then(|v| v.parse().ok())) {
        prep(&mut eng)?;
        let pos: Vec<u32> = (pfx as u32..(pfx + t) as u32).collect();
        eng.stage_chunk(0, &toks, &pos)?;
        if verify { eng.verify_launch_ops(0, t, 0, a)? } else { eng.prefill_launch_ops(0, t, 0, a)? };
        // The mHC stream buffers, read the same way: whichever of *them* differs names the kernel
        // that wrote it, which is a shorter path than reasoning backwards from `cur`.
        // Every per-token buffer the mHC block touches: the one whose rows diverge first names the
        // kernel that wrote it (route writes logits/post/mix, merge writes a/b).
        let bufs = [
            ("cur", eng.slots().cur, d),
            ("a", eng.slots().a, d),
            ("b", eng.slots().b, d),
            ("logits", eng.slots().logits, plan.hp.dims.n_route),
            ("post", eng.slots().post, 2),
            ("mix", eng.slots().mix, 4),
            ("route_in", eng.slots().route_in, d),
        ];
        let mut got: Vec<Vec<f32>> = Vec::new();
        for (_, off, w) in bufs.iter() {
            got.push(eng.read_f32(*off, t * *w)?);
        }
        eng.reset(0)?;
        let mut want: Vec<Vec<Vec<f32>>> = (0..bufs.len()).map(|_| Vec::new()).collect();
        for (r, &tok) in prompt.iter().enumerate().take(t) {
            eng.stage(0, tok, r as u32)?;
            eng.launch_ops(0, 0, b)?;
            for (k, (_, off, w)) in bufs.iter().enumerate() {
                want[k].push(eng.read_f32(*off, *w)?);
            }
        }
        let row = |g: &[f32], w: &[Vec<f32>], width: usize| -> String {
            (0..t).map(|r| format!("{:.1e}", sn_core::oracle::nmse(&g[r * width..(r + 1) * width], &w[r]))).collect::<Vec<_>>().join(",")
        };
        let mut out2 = String::new();
        for (k, (name, _, w)) in bufs.iter().enumerate() {
            out2 += &format!("    {name}[{}]
", row(&got[k], &want[k], *w));
        }
        out += &format!("  chunk ops ..{a} vs decode ops ..{b}:
{out2}");
        return Ok(out);
    }
    for (il, end, de) in rows.iter().take(80) {
        // The chunked path, up to this boundary.
        prep(&mut eng)?;
        let pos: Vec<u32> = (pfx as u32..(pfx + t) as u32).collect();
        eng.stage_chunk(0, &toks, &pos)?;
        if verify { eng.verify_launch_ops(0, t, 0, *end)? } else { eng.prefill_launch_ops(0, t, 0, *end)? };
        let got = eng.read_f32(eng.slots().cur, t * d)?;
        let ga = eng.read_f32(eng.slots().a, t * d)?;
        if Some(*il) == dump_at {
            out += &format!("  --- chunk program, execution {il} ---\n");
            for l in if verify { eng.verify_ops(0, t, 0, *end)? } else { eng.prefill_ops(0, t, 0, *end)? } {
                out += &format!("    {l}\n");
            }
            out += &format!("  --- decode program, execution {il} ---\n");
            for l in eng.decode_ops(0, *de) {
                out += &format!("    {l}\n");
            }
        }
        // The per-token path over the same prefix, one snapshot per token: if row 0 already differs
        // a within-row stride is wrong; if only later rows do, it is the token stride or a position.
        prep(&mut eng)?;
        let mut want_rows: Vec<Vec<f32>> = Vec::new();
        let mut wa: Vec<Vec<f32>> = Vec::new();
        for (r, &tok) in toks.iter().enumerate().take(t) {
            eng.stage(0, tok, (pfx + r) as u32)?;
            eng.launch_ops(0, 0, *de)?;
            want_rows.push(eng.read_f32(eng.slots().cur, d)?);
            wa.push(eng.read_f32(eng.slots().a, d)?);
        }
        let per_row: Vec<String> = (0..t)
            .map(|r| format!("{:.1e}", sn_core::oracle::nmse(&got[r * d..(r + 1) * d], &want_rows[r])))
            .collect();
        let arow: Vec<String> = (0..t).map(|r| format!("{:.1e}", sn_core::oracle::nmse(&ga[r * d..(r + 1) * d], &wa[r]))).collect();
        out += &format!(
            "  boundary {il:>4} (ops ..{end:>4}): NMSE {} rows[{}] a[{}]\n",
            sn_core::oracle::nmse(&got[(t - 1) * d..t * d], &want_rows[t - 1]),
            per_row.join(","),
            arow.join(",")
        );
    }
    // And once with the head included (the output norm, the vocabulary matmul, the sample): the
    // boundaries above stop at the trunk, so the head is the one part they cannot see.
    prep(&mut eng)?;
    let pos: Vec<u32> = (pfx as u32..(pfx + t) as u32).collect();
    eng.stage_chunk(0, &toks, &pos)?;
    if verify { eng.verify_launch_ops(0, t, 0, usize::MAX)? } else { eng.prefill_launch_ops(0, t, 0, usize::MAX)? };
    let got = eng.logits()?;
    prep(&mut eng)?;
    for (r, &tok) in toks.iter().enumerate().take(t) {
        eng.stage(0, tok, (pfx + r) as u32)?;
        eng.launch_all(0)?;
    }
    let want = eng.logits()?;
    out += &format!("  head included: NMSE {}\n", sn_core::oracle::nmse(&got, &want));
    Ok(out)
}
