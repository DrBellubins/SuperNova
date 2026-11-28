//! Phase 8 gates: the prefill fast path.
//!
//! Two things are asserted here, and neither is covered anywhere else in the workspace.
//!
//! 1. **Every chunk kernel, against the arithmetic it replaces.** `sn_core::oracle` for the shapes
//!    the model actually has (16 q-heads, 4 kv-heads, 32 v-heads, 4096-wide rows), and — where a
//!    batched kernel replaces a kernel Phase 6 already proves — a *bit-exact* comparison against
//!    that kernel. The second comparison is the important one for attention: with the deterministic
//!    ~1e3-magnitude inputs the check uses, a softmax is peaked enough that an f32 oracle
//!    comparison is ill-conditioned, so "identical to `sn_attn_decode_f32` for every query in the
//!    chunk, over an existing prefix, for both KV kinds" is the statement that actually holds.
//!
//! 2. **The chunked forward against the per-token forward**, through the real checkpoint: logits
//!    within 1e-4 NMSE and the same sampled token, for a chunk of 1, 2, the whole prompt, and a
//!    chunk larger than the prompt (which exercises the remainder split). This is the plan's gate,
//!    "output still matching the naive path". A single wrong stride in a batched kernel is not a
//!    fault here — it is a plausible continuation, which is why the whole-program comparison exists
//!    next to the per-kernel ones.
//!
//! Skip convention as in `phase5.rs` / `phase7.rs`: no device, no kernel image, or no checkpoint
//! prints a reason.

mod common;
use common::{images, model_path};

/// The model's real head geometry, resolved from the checkpoint: the checks below are only
/// meaningful if they run the widths the engine runs.
fn plan_of(model: &str) -> sn_core::plan::Plan {
    let g = sn_core::gguf::Gguf::open(model).unwrap();
    sn_core::plan::Plan::build(sn_core::plan::Hyperparams::from_gguf(&g).unwrap()).unwrap()
}

#[test]
fn chunk_kernels_match_the_oracle_and_the_decode_kernels() {
    let imgs = images();
    if imgs.is_empty() {
        eprintln!("skip chunk-kernel gate: no kernel images in Engine/target/hip (run Tools/build-kernels.sh)");
        return;
    }
    let Some(model) = model_path() else {
        eprintln!("skip chunk-kernel gate: no checkpoint (set SUPERNOVA_MODEL)");
        return;
    };
    let plan = plan_of(&model);
    let mut sub = match sn_hip::Substrate::open() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skip chunk-kernel gate: {e}");
            return;
        }
    };
    let mut reg = sn_hip::KernelRegistry::new();
    for p in &imgs {
        if let Err(e) = reg.add_image(&sub.dev, p) {
            eprintln!("skip chunk-kernel gate: {p}: {e}");
            return;
        }
    }
    sn_hip::ops::register_phase4(&sub.dev, &mut reg).unwrap();
    sn_hip::gemm::register_phase5(&sub.dev, &mut reg).unwrap();
    sn_hip::phase6::register_phase6(&sub.dev, &mut reg).unwrap();
    if sn_hip::prefill::register_phase8(&sub.dev, &mut reg).is_err() {
        eprintln!("skip chunk-kernel gate: no phase8 image (run Tools/build-kernels.sh)");
        return;
    }
    let p6 = sn_hip::phase6::Phase6::resolve(&reg).unwrap();
    let k8 = sn_hip::prefill::ChunkKernels::resolve(&reg).unwrap();
    let mut h = sn_hip::check::Harness::open(&mut sub, &mut reg).unwrap();
    let checks = sn_hip::prefill::chunk_checks(&k8, &p6, &mut h, &plan.hp.dims, plan.hp.d_conv, plan.hp.rms_eps).unwrap();
    let failing: Vec<_> = checks.iter().filter(|c| !c.ok()).collect();
    for c in &failing {
        eprintln!("{} NMSE {:.3e} max_abs {:.3e} > gate {:.0e}", c.name, c.nmse, c.max_abs, c.gate);
    }
    assert!(checks.len() >= 40, "the Phase 8 check set shrank to {} - a check was removed, not fixed", checks.len());
    assert!(failing.is_empty(), "{} of {} Phase 8 checks failing", failing.len(), checks.len());
}

/// The plan's gate: `NMSE <= 1e-4` against the per-token path, and the same sampled token.
#[test]
fn prefill_agrees_with_the_per_token_path() {
    let imgs = images();
    if imgs.is_empty() {
        eprintln!("skip prefill gate: no kernel images");
        return;
    }
    let Some(model) = model_path() else {
        eprintln!("skip prefill gate: no checkpoint (set SUPERNOVA_MODEL)");
        return;
    };
    let rel = "Docs/golden/tokens/p1-capital.ids";
    let Some(path) = sn_core::paths::resolve_file(rel) else {
        eprintln!("skip prefill gate: {rel} not found from this working directory");
        return;
    };
    let prompt = match sn_hip::driver::read_ids(path.to_str().unwrap()) {
        Ok(v) if v.len() >= 3 => v,
        _ => {
            eprintln!("skip prefill gate: could not read prompt ids from {path:?}");
            return;
        }
    };
    let g = sn_core::gguf::Gguf::open(&model).unwrap();
    let plan = sn_core::plan::Plan::build(sn_core::plan::Hyperparams::from_gguf(&g).unwrap()).unwrap();
    let cfg = sn_hip::driver::EngineCfg {
        n_ctx: 1024,
        n_seq: 1,
        n_snap: 1,
        kv: sn_hip::cache::KvKind::F16,
        fusion: sn_hip::driver::launchable_fusion(),
        drop_classes: Vec::new(),
        drop_match: None,
        n_chunk: 256,
        n_draft: 0, // Phase 9 fields must not change a Phase 8 measurement
    };
    let mut eng = match sn_hip::driver::Engine::open(&g, &plan, &cfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("skip prefill gate: {e}");
            return;
        }
    };
    // The reference: the per-token loop, which the Phase 6/7 gates already pin to the fork.
    eng.reset(0).unwrap();
    for (p, &tok) in prompt.iter().enumerate() {
        eng.step(0, tok, p as u32).unwrap();
    }
    let naive = eng.logits().unwrap();
    let naive_top = eng.sampled().unwrap();

    // Chunk 1 runs the *chunk* program one token at a time: every offset, stride and grid a chunk
    // uses, without any multi-token code being exercised. It is not bit-identical to the reference
    // (a T = 1 tiled GEMM sums in a different order than the GEMV), which is why the bound is 1e-4
    // rather than zero.
    for chunk in [1usize, 2, prompt.len(), 256] {
        eng.reset(0).unwrap();
        eng.prefill(0, &prompt, chunk).unwrap();
        let got = eng.logits().unwrap();
        let top = eng.sampled().unwrap();
        let nmse = sn_core::oracle::nmse(&got, &naive);
        assert!(nmse <= 1e-4, "chunk {chunk}: logits {nmse:.3e} NMSE away from the per-token path (gate 1e-4)");
        assert_eq!(top, naive_top, "chunk {chunk}: sampled {top} where the per-token path samples {naive_top} (NMSE {nmse:.3e})");
        assert_eq!(eng.sessions().len(0), prompt.len(), "chunk {chunk}: the cache must hold the prompt once, not once per chunk");
    }
}

/// The cache the prefill path leaves behind has to be indistinguishable from the one the per-token
/// path leaves: same positions, same length, and a decode step on top of it producing the same
/// continuation. A prefill that filled the KV rows but left the GDN state half-written would keep
/// producing logits - just not ones that continue the prompt.
#[test]
fn a_prefilled_sequence_continues_like_a_per_token_one() {
    let imgs = images();
    let Some(model) = model_path() else {
        eprintln!("skip continuation gate: no checkpoint (set SUPERNOVA_MODEL)");
        return;
    };
    if imgs.is_empty() {
        eprintln!("skip continuation gate: no kernel images");
        return;
    }
    let g = sn_core::gguf::Gguf::open(&model).unwrap();
    let plan = sn_core::plan::Plan::build(sn_core::plan::Hyperparams::from_gguf(&g).unwrap()).unwrap();
    let cfg = sn_hip::driver::EngineCfg { n_ctx: 1024, n_seq: 1, n_snap: 1, kv: sn_hip::cache::KvKind::F16, n_chunk: 256, ..Default::default() };
    let mut eng = match sn_hip::driver::Engine::open(&g, &plan, &cfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("skip continuation gate: {e}");
            return;
        }
    };
    let ids = ["p1-capital", "p5-loop-pressure"].map(|id| {
        sn_core::paths::resolve_file(&format!("Docs/golden/tokens/{id}.ids"))
            .and_then(|p| sn_hip::driver::read_ids(p.to_str().unwrap()).ok())
    });
    let (a, b): (Vec<u32>, Vec<u32>) = match (ids[0].clone(), ids[1].clone()) {
        (Some(a), Some(b)) if a.len() >= 3 && b.len() >= 3 => (a, b),
        _ => {
            eprintln!("skip continuation gate: prompt ids unavailable");
            return;
        }
    };
    // The continuation, in the engine's own terms: sample, step, sample.
    let cont = |eng: &mut sn_hip::driver::Engine, n: usize| -> Vec<u32> {
        let mut out = Vec::new();
        let mut tok = eng.sampled().unwrap();
        for pos in (eng.sessions().len(0) as u32..).take(n) {
            out.push(tok);
            eng.step(0, tok, pos).unwrap();
            tok = eng.sampled().unwrap();
        }
        out
    };
    for prompt in [&a, &b] {
        eng.reset(0).unwrap();
        eng.prefill(0, prompt, 64).unwrap();
        assert_eq!(eng.sessions().len(0), prompt.len(), "prefill must add the prompt to the cache once");
        let chunked = cont(&mut eng, 4);
        eng.reset(0).unwrap();
        for (p, &tok) in prompt.iter().enumerate() {
            eng.step(0, tok, p as u32).unwrap();
        }
        let per_token = cont(&mut eng, 4);
        assert_eq!(chunked, per_token, "4 steps after a chunked prefill != 4 steps after a per-token prompt ({} tokens)", prompt.len());
    }
}
