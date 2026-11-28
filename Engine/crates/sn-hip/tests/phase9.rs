//! Phase 9 gate: MTP speculative decoding must not change what the model says.
//!
//! The design plan states the gate as "end-to-end decode ≥ 32 t/s with output bit-identical to
//! non-speculative decoding at the same seed". The throughput half is a measurement and lives in
//! `Docs/bench.md` §8; the correctness half is here, and it is the half that can actually be
//! asserted. It is a token-for-token equality against the non-speculative run, not a similarity
//! score, for the reason Phase 8 wrote down: a speculative decoder that is quietly wrong is not
//! 5 % worse, it is a different text.
//!
//! Why this is the load-bearing test rather than a numerical tolerance: acceptance is decided by
//! comparing the model's own argmax at a position against a drafted token, so any difference in the
//! verify path's *arithmetic* (a row GEMV that accumulates in a different order, a GDN state rolled
//! back to the wrong boundary, an off-by-one position) changes which tokens get accepted and then
//! changes the text. The row GEMVs are separately asserted bit-identical to the decode GEMVs
//! (`sn gpu gemm --rows`, `gemm::rows_checks`); what is asserted here is the loop around them -
//! accept, reject, roll back the KV length, restore the GDN state, and continue.
//!
//! The acceptance rate is asserted as a floor, not an exact number: a rate near zero means the MTP
//! program is wired wrong (concatenation order, `enorm`/`hnorm` swapped, the hidden handed over from
//! the wrong row), and that failure mode is invisible in the token equality above, because rejecting
//! every draft still produces the correct tokens - just slowly.
//!
//! Skip convention as in `phase7.rs` / `phase8.rs`: no device, no kernel image, or no checkpoint
//! prints a reason.

mod common;
use common::{images, model_path};

fn ids(name: &str) -> Option<Vec<u32>> {
    sn_core::paths::resolve_file(&format!("Docs/golden/tokens/{name}.ids"))
        .and_then(|p| sn_hip::driver::read_ids(p.to_str().unwrap()).ok())
}

#[test]
fn speculative_decode_emits_the_same_tokens_as_greedy() {
    let Some(model) = model_path() else {
        eprintln!("skip: no checkpoint (set SUPERNOVA_MODEL)");
        return;
    };
    if images().is_empty() {
        eprintln!("skip: no kernel images (Tools/build-kernels.sh)");
        return;
    }
    let prompt = match ids("p1-capital") {
        Some(p) => p,
        None => {
            eprintln!("skip: no golden prompt (Docs/golden/tokens)");
            return;
        }
    };
    if prompt.len() < 4 {
        eprintln!("skip: no golden prompt");
        return;
    }
    let g = sn_core::gguf::Gguf::open(&model).unwrap();
    let plan = sn_core::plan::Plan::build(sn_core::plan::Hyperparams::from_gguf(&g).unwrap()).unwrap();
    if !plan.execs.iter().any(|e| e.mtp != 0) {
        eprintln!("skip: this checkpoint has no MTP block");
        return;
    }

    // One engine, both paths. `Engine::reset` zeroes this sequence's GDN regions along with its
    // lengths, which is what makes the second run a comparison rather than a continuation of the
    // first (and a second engine is not an option: the weights alone are 5.5 GiB).
    let cfg = sn_hip::driver::EngineCfg {
        n_ctx: 1024,
        n_seq: 1,
        n_snap: 1,
        kv: sn_hip::cache::KvKind::F16,
        n_chunk: 512,
        // Draft length 1: the configuration this phase reaches the gate in. Length 2 and above need
        // more than one mid-chunk GDN snapshot, which is the open defect recorded in
        // Docs/design-plan.md and Docs/bench.md §8.
        n_draft: 1,
        ..Default::default()
    };
    let mut eng = match sn_hip::driver::Engine::open(&g, &plan, &cfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("skip: engine did not open: {e}");
            return;
        }
    };
    let n_new = 12;

    let want = eng.generate(0, &prompt, n_new, 0, |_, _, _| {}).unwrap();
    eng.reset(0).unwrap();
    let (got, st) = eng
        .generate_spec(
            0,
            &prompt,
            n_new,
            512,
            sn_hip::driver::Accept::Greedy,
            0x5EED,
            false,
            |_, _, _| {},
        )
        .unwrap();

    // The gate.
    let first_diff = want.iter().zip(got.iter()).position(|(a, b)| a != b);
    assert_eq!(first_diff, None, "speculative decode diverged from greedy: greedy {:?} vs speculative {:?}", want, got);
    assert_eq!(got.len(), want.len());

    // The tripwire for a draft program that runs but does not predict.
    eprintln!(
        "acceptance: {}/{} drafts = {:.1} %, {:.2} tokens per verify step, {} rollbacks",
        st.accepted,
        st.drafted,
        100.0 * st.accept_rate(),
        st.per_cycle(),
        st.rolled_back
    );
    assert!(st.drafted >= n_new / 2, "the draft loop ran {} drafts for {} tokens", st.drafted, n_new);
    assert!(st.accept_rate() > 0.2, "acceptance {} % - the MTP program is predicting nothing (check the enorm/hnorm concatenation order, the h_hidden row, and the draft position)", 100.0 * st.accept_rate());
    // Rollbacks must actually happen for the rollback path (KV truncation + GDN restore) to be
    // covered by this test at all.
    assert!(st.rolled_back >= 1, "no rejection in {} cycles - the rollback path is not covered", st.cycles);
}

#[test]
fn a_rejected_cycle_leaves_the_caches_consistent() {
    // The host half of the rollback, without a device: after a cycle that kept `a` of `d` drafts,
    // the trunk cache length is the accepted prefix and the draft block's cache - which grows once
    // per draft, not once per accepted token - is back to the rows that describe real tokens.
    use sn_hip::cache::Sessions;
    let mut s = Sessions::new(1, 4);
    for (pos, _) in (0..6).enumerate().take(6) {
        s.append(0, pos as u32).unwrap();
    }
    let base = s.len(0);
    // A draft chain at positions 6, 7, 8.
    for j in 0..3u32 {
        s.append_mtp(0, 6 + j).unwrap();
    }
    assert_eq!(s.mtp_len(0), 3);
    // The verify program staged all three of its rows: the trunk cache now holds the newest accepted
    // token plus the drafts, and each token boundary has a snapshot that names a real length.
    for j in 0..3u32 {
        s.append(0, 6 + j).unwrap();
    }
    assert_eq!(s.len(0), base + 3);
    for j in 0..3usize {
        s.note_snapshot(0, j, base + j + 1, (6 + j) as i64).unwrap();
    }
    // Two drafts accepted: the third row is not reachable, and the draft row that described it is
    // dropped from a cache whose length is not the trunk's.
    s.truncate_mtp(0, 1).unwrap();
    assert_eq!(s.mtp_len(0), 2);
    assert_eq!(s.mtp_last_pos(0), 7);
    // Slot j is the boundary "after token index j" = `base + j + 1` rows, which is exactly what a
    // cycle that accepted `a` drafts needs: `restore(a)` leaves the newest accepted token plus the
    // accepted drafts, and nothing else.
    s.restore(0, 1).unwrap();
    assert_eq!(s.len(0), base + 2, "the rows past the accepted prefix must not be reachable");
    assert_eq!(s.last_pos(0), 7);
    // And the next cycle's draft position must still be monotone.
    s.append_mtp(0, 8).unwrap();
}
