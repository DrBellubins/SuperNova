//! Phase 10.4 on the engine side: the device sampler chain, its staging, and the request semantics
//! that go with it (stopping, `logprobs`, the grammar mask).
//!
//! The rule this module obeys is the one the design plan states as P1: **one graph launch, zero
//! copies and zero syncs per token**. The sampler parameters therefore cannot be launch arguments —
//! they are a block of pinned memory the graph copies into a device slot on every replay, and the
//! kernels branch on it. That is what lets a server change `top_p` between two requests without
//! rebuilding, recapturing or re-uploading anything.
//!
//! Two decode programs exist per sequence, and only differ in their tail:
//!
//! * the **greedy** one `decode::compile` already produced, ending in `sn_argmax_f32`. It is the
//!   program every gate from Phases 3-9 is stated on, and building the sampled program must not
//!   change one op of it;
//! * the **sampled** one, [`sampled_spec`]: the same ops with the argmax *replaced* by the chain
//!   implemented in `kernels/phase10.hip` and specified in `sn_core::sampler`.
//!
//! The chain (one launch per stage, each internally guarded by the parameter block, so a stage that
//! the request did not ask for costs an early-exit launch and nothing else):
//!
//! ```text
//! reset  prep[penalties, mask, /temp, max]  sum[Z, moments]
//!   top-k  [domain hist find hist find kill]      sum
//!   typ-p  [moments kill]
//!   top-p  [domain hist find hist find kill]
//!   min-p  [kill]
//!   draw[gumbel race]  emit -> PIN_SAMPLE, chosen logprob
//!   n_probs[domain hist find hist find collect emit] -> PIN_LOGP
//! ```
//!
//! The mask is the one deliberate exception, and the design plan scopes it: a request that asks for a
//! grammar has a host that touches every token, so the mask bitmap is uploaded outside the graph
//! before each replay. The unconstrained path — which is what every number in `Docs/bench.md` was
//! measured with — keeps one launch and no syncs.

use sn_core::sampler::Params;

use crate::decode::{Bases, OpSpec, ProgramSpec, Slots};
use crate::hip::{check, Device, HipApi};
use crate::program::Arg;
use crate::kernels::{DType, KernelRegistry};

/// Workgroup of every stage. Mirrors `SN_SAMP_BLOCK` in `kernels/phase10.hip`.
pub const SAMP_BLOCK: u32 = 256;
/// Histogram bins per level. Mirrors `SN_HIST_BINS`.
pub const HIST_BINS: usize = 4096;
/// The largest penalty window the device kernel scans. Mirrors `SN_MAX_RING`, and equals
/// `sn_core::sampler::MAX_PENALTY_WINDOW`.
pub const MAX_RING: usize = 512;
/// The largest `n_probs` the staging collects. Mirrors `SN_MAX_PAIRS`; the request layer clamps to
/// `sn_core::sampler::MAX_PROBS` (20), so there is room for ties.
pub const MAX_PAIRS: usize = 32;

// --- the parameter block: one f32 word per slot, ints written as bits (as everywhere in this crate)
pub const PF_TEMP: usize = 0;
pub const PF_TOPP: usize = 1;
pub const PF_MINP: usize = 2;
pub const PF_TYPP: usize = 3;
pub const PF_REPEAT: usize = 4;
pub const PF_FREQ: usize = 5;
pub const PF_PRESENT: usize = 6;
pub const PI_TOPK: usize = 8;
pub const PI_LASTN: usize = 9;
pub const PI_SEED: usize = 10;
pub const PI_STEP: usize = 11;
pub const PI_NPROBS: usize = 12;
pub const PI_VOCAB: usize = 13;
pub const PI_MASK: usize = 14;
pub const PI_RINGN: usize = 15;
/// Words in the parameter block.
pub const PARAMS_WORDS: usize = 64;

// --- the device scratch block (`sc` in the kernels)
pub const SC_MAX: usize = 0;
#[allow(dead_code)]
pub const SC_Z: usize = 1;
pub const SC_THR_K: usize = 10;
pub const SC_THR_P: usize = 11;
pub const SC_THR_R: usize = 12;
#[allow(dead_code)]
pub const SC_CURSOR: usize = 15;
/// The scratch block is this many f32 words; `SC_WIN` (14) must stay 8-byte aligned for the u64 winner.
pub const SCRATCH_WORDS: usize = 64;
/// Histogram floats: two buffers (coarse, refined) of count + mass per bin.
pub const HIST_WORDS: usize = 4 * HIST_BINS;

// --- the pinned staging (`decode::PIN_*` siblings; sized by `prefill::pinned_bytes`)
/// The sampler parameter block, copied into `slots.s_pin` by the graph on every replay.
pub const PIN_SAMP: usize = 6144;
/// The penalty window, copied into `slots.s_ring` on every replay.
pub const PIN_RING: usize = PIN_SAMP + 4 * PARAMS_WORDS;
/// The grammar mask: `vocab / 8` bytes, uploaded by the driver (not the graph) before a replay.
pub const PIN_MASK: usize = PIN_RING + 4 * MAX_RING;
/// The logprob staging, written by the device:
/// `[0]` the chosen token's logprob (f32), `[1]` the pair count (i32), then `count` pairs of
/// `(id: i32, logprob: f32)`. The device half is `sn_sample_probs_emit`.
/// The layout is byte offsets throughout — the same numbers the kernels get added to `bases.pinned`,
/// and the same numbers `read_logp` indexes the pinned slice with. (An earlier version mixed words and
/// bytes here, which placed the logprob block *inside* the tail of the mask block: harmless only
/// because the mask is uploaded before the replay that writes the logprobs, which is exactly the kind
/// of accident that changes shape when the op order changes.)
pub const PIN_LOGP: usize = PIN_MASK + PIN_MASK_BYTES;
/// Bytes of pinned staging the sampler needs beyond the prefill layout.
pub const PIN_MASK_BYTES: usize = 32_000; // 256_000 tokens / 8, the widest checkpoint this opens
/// The end of the sampler's pinned region.
pub const PIN_END: usize = PIN_LOGP + 4 * (2 + 2 * MAX_PAIRS);

fn i(v: i32) -> Arg {
    Arg::I32(v)
}

/// The word index of a parameter block slot inside the pinned slot, as a byte offset.
pub fn pin_offset(word: usize) -> usize {
    PIN_SAMP + 4 * word
}

fn word(bytes: &mut [u8], at: usize, bits: [u8; 4]) {
    bytes[at..at + 4].copy_from_slice(&bits);
}
fn put_f(bytes: &mut [u8], word_idx: usize, v: f32) {
    word(bytes, PIN_SAMP + 4 * word_idx, v.to_le_bytes());
}
fn put_i(bytes: &mut [u8], word_idx: usize, v: i32) {
    word(bytes, PIN_SAMP + 4 * word_idx, v.to_le_bytes());
}

/// Stage one request's sampling parameters into the pinned block, and say how long the penalty window
/// is. `step` is the token index within the request: the stream is `hash(seed, step, index)`, so a
/// rollback that re-generates position *n* re-derives the same stream instead of advancing a new one.
pub fn stage_params(bytes: &mut [u8], p: &Params, vocab: usize, step: u32, mask_on: bool, hist_len: usize) -> usize {
    put_f(bytes, PF_TEMP, p.temp);
    put_f(bytes, PF_TOPP, p.top_p);
    put_f(bytes, PF_MINP, p.min_p);
    put_f(bytes, PF_TYPP, p.typ_p);
    put_f(bytes, PF_REPEAT, p.repeat);
    put_f(bytes, PF_FREQ, p.freq);
    put_f(bytes, PF_PRESENT, p.present);
    put_i(bytes, PI_TOPK, p.top_k);
    put_i(bytes, PI_LASTN, p.penalty_last_n);
    put_i(bytes, PI_SEED, p.seed as i32);
    put_i(bytes, PI_STEP, step as i32);
    put_i(bytes, PI_NPROBS, p.n_probs as i32);
    put_i(bytes, PI_VOCAB, vocab as i32);
    put_i(bytes, PI_MASK, mask_on as i32);
    // The ring holds what the host actually had: the window size is an upper bound, not the length.
    // Reading past the staged ids would count whatever the previous request left there — which is a
    // penalty applied to tokens nobody generated, and it only shows up as "style drift". Penalties off
    // means 0, so the device kernel skips the window scan rather than scanning it for nothing.
    let ring_n = if p.penalty_last_n > 0 && (p.repeat != 1.0 || p.freq != 0.0 || p.present != 0.0) {
        (p.penalty_last_n.clamp(0, MAX_RING as i32) as usize).min(hist_len)
    } else {
        0
    };
    put_i(bytes, PI_RINGN, ring_n as i32);
    ring_n
}

/// Stage the penalty window: the accepted tokens, newest last, padded to `n`. The device counts
/// occurrences by scanning this, so there is no persistent count array to keep in sync — and nothing a
/// rollback can get wrong.
pub fn stage_ring(bytes: &mut [u8], ring: &[u32], n: usize) {
    for k in 0..n {
        let o = PIN_RING + 4 * k;
        let t = ring.get(k).copied().unwrap_or(0);
        bytes[o..o + 4].copy_from_slice(&t.to_le_bytes());
    }
}

/// Read the logprob staging back after a replay: the chosen token's logprob, and the staged
/// `(id, logprob)` pairs.
pub fn read_logp(bytes: &[u8]) -> (f32, Vec<(u32, f32)>) {
    let word = |k: usize| -> [u8; 4] {
        let o = PIN_LOGP + 4 * k;
        [bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]
    };
    let logprob = f32::from_le_bytes(word(0));
    let n = i32::from_le_bytes(word(1)).clamp(0, MAX_PAIRS as i32) as usize;
    let mut pairs = Vec::with_capacity(n);
    for k in 0..n {
        let id = u32::from_le_bytes(word(2 + 2 * k));
        let lp = f32::from_le_bytes(word(3 + 2 * k));
        pairs.push((id, lp));
    }
    (logprob, pairs)
}

/// The sampled variant of a compiled decode step: the same ops, with the greedy argmax replaced by the
/// sampler chain, and two more pinned input nodes (the parameter block and the penalty window).
///
/// Deliberately built by *cloning* the greedy spec rather than recompiling: that is what makes "the
/// sampled program differs from the measured one only in its tail" a property of the code rather than
/// a claim.
pub fn sampled_spec(
    spec: &ProgramSpec,
    slots: &Slots,
    bases: &Bases,
    vocab: usize,
) -> sn_core::error::Result<(ProgramSpec, std::ops::Range<usize>)> {
    use sn_core::error::Error;
    if slots.s_w == 0 {
        return Err(Error::msg("the arena has no sampler slots (Slots::reserve_sampler was not called)"));
    }
    let ops: Vec<OpSpec> = spec
        .ops
        .iter()
        .filter(|o| o.class != "sample")
        .cloned()
        .collect();
    let dropped = spec.ops.len() - ops.len();
    if dropped != 1 {
        return Err(Error::msg(format!(
            "expected exactly one sampling op in the decode program, found {dropped} - the sampled \
             program replaces the greedy argmax, so it has to be able to find it"
        )));
    }
    let mut inputs = spec.inputs.clone();
    inputs.push(("sampler params".to_string(), bases.activations + slots.s_pin as u64, bases.pinned + PIN_SAMP as u64, 4 * PARAMS_WORDS));
    inputs.push(("sampler ring".to_string(), bases.activations + slots.s_ring as u64, bases.pinned + PIN_RING as u64, 4 * MAX_RING));

    let n = bases.activations;
    let a = |off: usize| Arg::Ptr(n + off as u64);
    let (sc, hist, pin, w) = (slots.s_sc, slots.s_hist, slots.s_pin, slots.s_w);
    let vocab_blocks = vocab.div_ceil(SAMP_BLOCK as usize) as u32;
    let grid_full = [vocab_blocks, 1, 1];
    let grid_one = [1, 1, 1];
    let mut out = ops;
    let start = out.len();
    let mut push = |label: &'static str, kernel: &'static str, grid: [u32; 3], args: Vec<Arg>| {
        out.push(OpSpec {
            label: label.to_string(),
            class: "sample",
            kernel: kernel.to_string(),
            pending: false,
            grid,
            block: SAMP_BLOCK,
            shared: 0,
            args,
        });
    };
    // One threshold search: point the histogram at the coarse domain, bin it, walk the counts/masses
    // down to `need` (which the kernel reads from parameter word `src`, so the value is per-request
    // and the program is not), bin the crossing bin again, and publish the refined threshold into
    // scratch word `dst`. `mode` is what to accumulate and is the stage's own on/off guard.
    let select = |push: &mut dyn FnMut(&'static str, &'static str, [u32; 3], Vec<Arg>), src: usize, mode: usize, dst: usize| {
        push("hist domain", "sn_sample_domain", grid_one, vec![a(sc), a(pin)]);
        push("hist coarse", "sn_sample_hist", grid_full, vec![a(w), a(sc), a(hist), a(pin), i(0), i(mode as i32)]);
        push("find coarse", "sn_sample_find", grid_one, vec![a(sc), a(hist), a(pin), i(src as i32), i(mode as i32), i(-1), i(0)]);
        push("hist refined", "sn_sample_hist", grid_full, vec![a(w), a(sc), a(hist), a(pin), i(1), i(mode as i32)]);
        push("find refined", "sn_sample_find", grid_one, vec![a(sc), a(hist), a(pin), i(src as i32), i(mode as i32), i(dst as i32), i(1)]);
    };
    push("sample reset", "sn_sample_reset", [32, 1, 1], vec![a(sc), a(hist), a(pin), i(0)]);
    push(
        "sample prep",
        "sn_sample_prep",
        grid_full,
        vec![a(slots.head), a(w), a(sc), a(pin), a(slots.s_ring), a(slots.s_mask)],
    );
    push("sample sum", "sn_sample_sum", grid_full, vec![a(w), a(sc), a(pin)]);
    // top-k first, in llama.cpp's chain order. It is the one filter that changes Z, so the moments are
    // rebuilt after it rather than before.
    select(&mut push, PI_TOPK, 0, SC_THR_K);
    push("sample kill top-k", "sn_sample_kill", grid_full, vec![a(w), a(sc), a(pin), i(0)]);
    // top-k changed which tokens survive, so Z and the moments are rebuilt — from zero, which is what
    // the accum-only reset is for.
    push("sample reset accum", "sn_sample_reset", [1, 1, 1], vec![a(sc), a(hist), a(pin), i(1)]);
    push("sample sum 2", "sn_sample_sum", grid_full, vec![a(w), a(sc), a(pin)]);
    push("sample typ moments", "sn_sample_typ_moments", grid_one, vec![a(sc), a(pin)]);
    push("sample kill typ-p", "sn_sample_kill", grid_full, vec![a(w), a(sc), a(pin), i(3)]);
    select(&mut push, PF_TOPP, 1, SC_THR_P);
    push("sample kill top-p", "sn_sample_kill", grid_full, vec![a(w), a(sc), a(pin), i(1)]);
    push("sample kill min-p", "sn_sample_kill", grid_full, vec![a(w), a(sc), a(pin), i(2)]);
    // The distribution the draw comes from — and therefore the distribution the staged
    // log-probabilities are log-probabilities *of* — is the one that survives every filter. Z1 had to
    // exist before typ-p and top-p to define them; ZT has to be rebuilt after the last kill, or the
    // reported logprob is normalised over a set that includes tokens that no longer exist (measured:
    // 0.13 nats low with min-p active, 7 nats with top-p).
    push("sample reset zt", "sn_sample_reset", grid_one, vec![a(sc), a(hist), a(pin), i(1)]);
    // The exponent shift for everything that follows is the largest value *still standing*, not the row
    // maximum: under a grammar mask the survivors can sit 70+ logits below the maximum, every shifted
    // exponential underflows, and the normalisation comes back exactly zero.
    push("sample survivor max", "sn_sample_maxsurvive", grid_full, vec![a(w), a(sc), a(pin)]);
    push("sample sum zt", "sn_sample_sum", grid_full, vec![a(w), a(sc), a(pin)]);
    push("sample draw", "sn_sample_draw", grid_full, vec![a(w), a(sc), a(pin)]);
    push(
        "sample emit",
        "sn_sample_emit",
        grid_one,
        vec![
            a(w),
            a(sc),
            a(pin),
            Arg::Ptr(bases.pinned + crate::decode::PIN_SAMPLE as u64),
            Arg::Ptr(bases.pinned + PIN_LOGP as u64),
        ],
    );
    // The top_logprobs staging: the same threshold search at k = n_probs over the *surviving*
    // distribution, then collect-and-sort into the pinned block. Guarded, so a request that did not ask
    // for logprobs pays three early exits.
    select(&mut push, PI_NPROBS, 2, SC_THR_R);
    push(
        "sample probs collect",
        "sn_sample_probs_collect",
        grid_full,
        vec![a(w), a(sc), a(pin), a(slots.s_stage_ids), a(slots.s_stage_v)],
    );
    push(
        "sample probs emit",
        "sn_sample_probs_emit",
        grid_one,
        vec![a(sc), a(pin), a(slots.s_stage_ids), a(slots.s_stage_v), Arg::Ptr(bases.pinned + PIN_LOGP as u64)],
    );
    let end = out.len();
    Ok((
        ProgramSpec {
            ops: out,
            inputs,
            fusion: spec.fusion,
            arena_bytes: spec.arena_bytes,
            exec_ends: Vec::new(),
        },
        start..end,
    ))
}

/// Register every `phase10.hip` entry point. Mirrors `phase6::register_phase6`.
pub fn register_phase10(dev: &Device, reg: &mut KernelRegistry) -> sn_core::error::Result<usize> {
    let mut n = 0;
    for name in [
        "sn_sample_reset",
        "sn_sample_prep",
        "sn_sample_sum",
        "sn_sample_hist",
        "sn_sample_find",
        "sn_sample_domain",
        "sn_sample_kill",
        "sn_sample_maxsurvive",
        "sn_sample_typ_moments",
        "sn_sample_draw",
        "sn_sample_emit",
        "sn_sample_probs_collect",
        "sn_sample_probs_emit",
    ] {
        reg.register(
            dev,
            &crate::kernels::Key { name: name.to_string(), shape: vec![], dtype: DType::Any },
            name,
            [SAMP_BLOCK, 1, 1],
        )?;
        n += 1;
    }
    Ok(n)
}

/// Upload a grammar mask (one bit per token, `vocab / 8` bytes) into the device slot the chain reads.
/// Outside the graph, and only ever called for a request that asked for a grammar — see the module
/// comment for why that is the documented exception rather than an oversight.
pub fn upload_mask(api: &HipApi, dst: u64, mask: &[u8], stream: crate::hip::HipStream) -> sn_core::error::Result<()> {
    check(
        "hipMemcpyAsync(mask)",
        api.hipMemcpyAsync.unwrap()(
            dst as *mut std::ffi::c_void,
            mask.as_ptr() as *const std::ffi::c_void,
            mask.len(),
            crate::hip::MEMCPY_HOST_TO_DEVICE,
            stream,
        ),
        api,
    )
}
