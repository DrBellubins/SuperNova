//! The sampler set (design-plan §7 Phase 10.4 item 2/3) — **the definition** of what a request's
//! sampling parameters mean, and the scalar oracle the device chain is gated against.
//!
//! Two implementations exist on purpose, and they are not interchangeable in role:
//!
//! * this module, serial f32 over a `&[f32]` of logits — the *definition*, and the oracle;
//! * `sn_hip::kernels`' `sn_sample_*` ops inside the decode graph — the *fast* one, which keeps the
//!   248 320-wide head on the device (reading it back is 0.97 MB and ~120 µs of PCIe plus a sync per
//!   token, and would break the one-launch-zero-syncs invariant Phases 7-9 are measured on).
//!
//! The gate between them (Docs/bench.md §9, `sn gpu sample`): the ids agree, `|Δ log p|` of the
//! chosen token is within f32 reduction noise, and a chi-square on sampled ids does not reject.
//!
//! # Chain order
//!
//! The order is llama.cpp's default chain (`common/common.h`'s `common_params_sampling::samplers`:
//! penalties, dry, top_n_sigma, top_k, typ_p, top_p, min_p, xtc, temperature), restricted to what
//! this engine implements — dry, top_n_sigma and xtc are accepted-and-ignored at the request layer,
//! mirostat answers 501:
//!
//! 1. **penalties** on the raw logits, over the last `penalty_last_n` tokens:
//!    `logit = if logit <= 0 { logit * repeat } else { logit / repeat }`, then
//!    `logit -= count * freq + (count > 0) * present`, with `count` the number of occurrences of that
//!    token inside the window. Identical to `llama_sampler_penalties_apply` (`src/llama-sampler.cpp`),
//!    including that `penalty_repeat` is applied to *every* token in the window, not once per kind.
//! 2. **grammar mask** — a disallowed token is set to [`NEG`], which every later stage treats as
//!    "not a candidate" ([`NEG`] is finite on purpose; see its doc).
//! 3. **top-k**: the k largest logits survive. Scale-invariant, so its position before temperature
//!    costs nothing.
//! 4. **typ-p** (locally typical): with `p = softmax` over the survivors, `E = Σ pᵢ·(-ln pᵢ)` and
//!    `Std = sqrt(Σ pᵢ·(-ln pᵢ - E)²)`; a survivor is kept while `|(-ln pᵢ) - E| ≤ typ_p·Std`.
//! 5. **top-p**: `p = softmax` over the survivors, sorted by descending logit, keep the smallest
//!    prefix whose cumulative mass reaches `top_p`.
//!
//! Steps 3 and 5 are implemented as a **threshold** (`keep every logit ≥ the boundary logit`), so a
//! token exactly tied with the boundary survives too, where the reference's partial sort would cut it.
//! On a real head that is unobservable — exact f32 ties at the boundary of a 248 320-way distribution
//! do not happen — and it is what lets both implementations be one pass instead of a sort.
//! 6. **min-p**: keep `logit ≥ max_logit + ln(min_p)` (the unsorted form, i.e. the threshold is
//!    relative to the *maximum surviving logit*).
//! 7. **temperature**: `logit / temp`. With `temp ≤ 0` the chain ends in an argmax instead of a draw —
//!    that is the greedy path every earlier gate is stated on, and it stays bit-identical to Phase 9.
//! 8. **draw** from `softmax(logit / temp)` over the survivors, or the argmax of them.
//!
//! Steps 4-6 each renormalise over the survivors of the previous step, exactly as the reference's
//! chain does when it calls `llama_sampler_softmax_impl` inside each sampler: the order of
//! top-k/typ-p/top-p/min-p therefore *is* observable, which is why it is written down here.
//!
//! # The random stream
//!
//! The device cannot afford an RNG state carried between tokens (a captured graph is replayed, and a
//! speculative rollback rewinds nothing in the RNG), so the stream is a pure function of
//! `(seed, step, index)` — [`rand_bits`]. A rollback therefore re-derives the same stream, which is a
//! correctness property and not an optimisation: the same `(seed, step)` must give the same token.
//! The draw itself is a **Gumbel-max race** ([`gumbel`]: `argmax(logit/temp + G)` with `G` standard
//! Gumbel), which is exactly a draw from the softmax distribution and needs one pass and no sort —
//! unlike inverse-CDF, which needs the cumulative sum, and unlike inverse-CDF the whole vocabulary
//! competes in parallel. [`sample_cdf`] is the same distribution drawn the serial way, and exists so
//! the chi-square half of the gate can run 10⁴ draws without hashing 10⁴ × 248 320 uniforms.

/// The killed-token logit. Finite, not `-inf`: several stages reduce over the array with `fmaxf`,
/// and `-inf - -inf` is a NaN in one of them (`expf` of a NaN poisons a sum). `-1e30` is far below
/// any real logit and `expf(-1e30 - m)` is exactly 0, so a killed token contributes nothing anywhere.
pub const NEG: f32 = -1.0e30;

/// The largest `top_logprobs` / `n_probs` the engine stages: 20 pairs is 160 bytes per token in the
/// pinned staging area, and it is also what the reference server clamps `top_logprobs` to.
pub const MAX_PROBS: usize = 20;

/// The longest penalty window the device penalty kernel can scan in one workgroup's shared memory.
/// `penalty_last_n` above this is clamped, not refused — the window only shapes style.
pub const MAX_PENALTY_WINDOW: i32 = 512;

/// A request's resolved sampling parameters. Defaults follow the design plan, not llama.cpp's
/// `common_params_sampling`: `temperature` absent means **greedy** ("0 (or absent with everything
/// else default) = greedy, which is the path every earlier gate is stated on"), so a request that
/// names nothing runs the same program as `sn run`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    /// `temperature` / `temp`. `<= 0` = greedy.
    pub temp: f32,
    /// `top_k`. `<= 0` = off.
    pub top_k: i32,
    /// `top_p`. `>= 1` = off.
    pub top_p: f32,
    /// `min_p`. `<= 0` = off.
    pub min_p: f32,
    /// `typ_p` / `top_p` alias `typical_p`. `>= 1` = off.
    pub typ_p: f32,
    /// `repeat_penalty` / `penalty_repeat`. `1.0` = off.
    pub repeat: f32,
    /// `frequency_penalty` / `penalty_freq`.
    pub freq: f32,
    /// `presence_penalty` / `penalty_present`.
    pub present: f32,
    /// `repeat_last_n` / `penalty_last_n`. `0` = off. Clamped to [`MAX_PENALTY_WINDOW`].
    pub penalty_last_n: i32,
    /// `seed`. The stream is `hash(seed, step, index)`, so it is stable across a rollback.
    pub seed: u32,
    /// `top_logprobs` / `n_probs`: how many `(id, logprob)` pairs to stage. `0` = only the chosen
    /// token's logprob. Clamped to [`MAX_PROBS`].
    pub n_probs: usize,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            typ_p: 1.0,
            repeat: 1.0,
            freq: 0.0,
            present: 0.0,
            penalty_last_n: 0,
            seed: 0,
            n_probs: 0,
        }
    }
}

/// `true` when the parameters select the greedy program: no draw, no filters, no penalties, no
/// staged top-k. This is the switch that picks the decode program, so it must mean exactly "the op
/// list `sn run` has always run".
pub fn is_greedy(p: &Params) -> bool {
    p.temp <= 0.0
        && p.top_k <= 0
        && p.top_p >= 1.0
        && p.min_p <= 0.0
        && p.typ_p >= 1.0
        && p.repeat == 1.0
        && p.freq == 0.0
        && p.present == 0.0
        && p.penalty_last_n <= 0
}

/// Parse the request's sampling fields, with llama.cpp's aliases on the same field, and reject a bad
/// value in a *known* field by naming the field. Unknown fields are the caller's business (they are
/// accepted and ignored — rejecting them is what breaks clients).
///
/// Ranges are the reference server's (`tools/server/server-schema.cpp`'s `field_num` bounds), and so
/// are the aliases. `frequency_penalty`/`presence_penalty` map straight onto `penalty_freq` /
/// `penalty_present` in this fork (server-schema.cpp:135,138 — no `/10` scaling).
pub fn from_json(body: &crate::json::Json) -> std::result::Result<Params, String> {
    from_json_with(body, Params::default())
}

/// The same, starting from the defaults a server was configured with (`nova.json`'s `sampling`
/// section, [`crate::config::sampling_defaults`]) instead of the built-in ones. A request that names
/// a field still decides that field: the defaults only say what a request that names *nothing* runs,
/// which is the only place a server's configuration can change what a model outputs.
pub fn from_json_with(body: &crate::json::Json, defaults: Params) -> std::result::Result<Params, String> {
    let mut p = defaults;
    // One reader for every numeric field: the first name in the list that is present wins, a `null`
    // is "absent", and anything that is not a number is a 400 naming the field it came in on.
    let num = |name: &str, aliases: &[&str]| -> std::result::Result<Option<f64>, String> {
        for key in std::iter::once(name).chain(aliases.iter().copied()) {
            if let Some(v) = body.get(key) {
                if v.is_null() {
                    continue;
                }
                // A numeric string is a number: `{"top_p": "0.9"}` is out in the wild, and the
                // reference's field visitor accepts it.
                if let Some(f) = v.as_f64() {
                    return Ok(Some(f));
                }
                if let Some(t) = v.as_str().and_then(|t| t.trim().parse::<f64>().ok()) {
                    return Ok(Some(t));
                }
                return Err(format!("{key} must be a number"));
            }
        }
        Ok(None)
    };
    macro_rules! field {
        ($name:expr, [$($alias:expr),*], $f:expr) => {
            if let Some(v) = num($name, &[$($alias),*])? { $f(&mut p, v) }
        };
    }
    macro_rules! set_f {
        ($name:expr, [$($alias:expr),*], $field:ident) => {
            field!($name, [$($alias),*], |p: &mut Params, v: f64| p.$field = v as f32)
        };
        ($name:expr, [$($alias:expr),*], $field:ident, $cast:ident) => {
            field!($name, [$($alias),*], |p: &mut Params, v: f64| p.$field = v as $cast)
        };
    }
    set_f!("temperature", ["temp"], temp);
    set_f!("top_k", [], top_k, i32);
    set_f!("top_p", [], top_p);
    set_f!("min_p", [], min_p);
    set_f!("typical_p", ["typ_p"], typ_p);
    set_f!("repeat_penalty", ["penalty_repeat"], repeat);
    set_f!("frequency_penalty", ["penalty_freq"], freq);
    set_f!("presence_penalty", ["penalty_present"], present);
    set_f!("repeat_last_n", ["penalty_last_n"], penalty_last_n, i32);
    set_f!("seed", [], seed, u32);
    field!("top_logprobs", ["n_probs"], |p: &mut Params, v: f64| p.n_probs = v.max(0.0) as usize);

    // Bounds, in the order a client is most likely to hit them, each naming its field. `temperature`
    // has no lower bound on purpose: a negative one is greedy in llama.cpp, not an error.
    if p.temp > 100.0 {
        return Err(format!("temperature must be <= 100 (got {})", p.temp));
    }
    if !(0.0..=1.0).contains(&p.top_p) {
        return Err(format!("top_p must be in [0, 1] (got {})", p.top_p));
    }
    if !(0.0..=1.0).contains(&p.min_p) {
        return Err(format!("min_p must be in [0, 1] (got {})", p.min_p));
    }
    if !(0.0..=1.0).contains(&p.typ_p) {
        return Err(format!("typical_p must be in [0, 1] (got {})", p.typ_p));
    }
    for (name, v) in [
        ("frequency_penalty", p.freq),
        ("presence_penalty", p.present),
    ] {
        if !(-2.0..=2.0).contains(&v) {
            return Err(format!("{name} must be in [-2, 2] (got {v})"));
        }
    }
    if p.penalty_last_n < 0 {
        // -1 means "the whole context" in llama.cpp; the engine's window is bounded.
        p.penalty_last_n = MAX_PENALTY_WINDOW;
    }
    if p.penalty_last_n > MAX_PENALTY_WINDOW {
        p.penalty_last_n = MAX_PENALTY_WINDOW;
    }
    if p.repeat < 0.0 {
        return Err(format!("repeat_penalty must be >= 0 (got {})", p.repeat));
    }
    if p.n_probs > MAX_PROBS {
        p.n_probs = MAX_PROBS;
    }
    Ok(p)
}

// ---------------------------------------------------------------------------
// the random stream
// ---------------------------------------------------------------------------

/// The per-token uniform stream: a murmur3 finalizer over `(seed, step, index)`. Chosen because it is
/// three multiplies and three shifts, so it is free next to the exp it feeds, and because it is a
/// pure function — the property the doc comment explains at the top of the module.
///
/// The device kernel and [`sample_gumbel`] must compute the *same* number from the *same* three u32s,
/// so this is the one place the mix is written, and `phase10.hip`'s `sn_rand_u32` mirrors it.
pub fn rand_bits(seed: u32, step: u32, index: u32) -> u32 {
    let mut x = seed
        .wrapping_mul(0x9E37_79B9)
        .rotate_left(17)
        .wrapping_add(step.wrapping_mul(0x85EBCA6B))
        .wrapping_add(index.wrapping_mul(0x27D4EB2D));
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846CA68B);
    x ^= x >> 16;
    x
}

/// A uniform in `(0, 1)`: the half-open bias is deliberate, `u == 0` would make `gumbel` +inf and
/// `u == 1` would make it -inf, and either poisons the race for the whole vocabulary.
pub fn uniform(bits: u32) -> f32 {
    // (bits + 0.5) / 2^32: the +0.5 keeps it away from 0, and the clamp away from 1, which the f32
    // round-trip *does* reach for the top of the range ((2^32 - 1 + 0.5)/2^32 rounds to 1.0) and
    // which would make `gumbel` -inf. `MAX_UNIFORM` is the largest f32 below 1 that keeps the gumbel
    // comfortably finite (-ln(1-MAX_UNIFORM) = 15.9). `sn_rand_gumbel` in phase10.hip clamps the
    // same way; a mismatch here is a sampler that is off by one ulp at the tail of the range.
    const MAX_UNIFORM: f32 = 1.0 - f32::EPSILON;
    let u = ((bits as f64) + 0.5) / 4294967296.0;
    let f = u as f32;
    // The clamp has to be on the f32: the f64 is below 1 for the whole top of the range, and the
    // cast still rounds up to exactly 1.0.
    if f >= 1.0 {
        MAX_UNIFORM
    } else {
        f
    }
}

/// A standard Gumbel(0,1) variate: `-ln(-ln(u))`. Adding it to log-probabilities and taking the
/// argmax *is* a categorical draw (the Gumbel-max trick), which is what makes the device draw a
/// single-pass argmax over `logit/temp + G`.
pub fn gumbel(bits: u32) -> f32 {
    let u = uniform(bits);
    -(-((u as f64).ln())).ln() as f32
}

// ---------------------------------------------------------------------------
// the chain, serial
// ---------------------------------------------------------------------------

/// A sampled token: the id, its log-probability under the chain's final distribution, and the
/// `n_probs` highest `(id, logprob)` pairs staged with it (empty when `n_probs == 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub id: usize,
    pub logprob: f32,
    pub top: Vec<(usize, f32)>,
}

/// `softmax` statistics of a slice treated as log-probabilities: the shift `m`, `ln Z` of
/// `Σ exp(xᵢ - m)`, and the sum of `pᵢ·xᵢ` / `pᵢ·xᵢ²` (in the shifted space) that typ-p needs.
pub struct Stats {
    pub m: f32,
    pub log_z: f64,
    pub sum_x: f64,
    pub sum_x2: f64,
    pub n: usize,
}

pub fn stats(x: &[f32]) -> Stats {
    let mut m = f32::NEG_INFINITY;
    for &v in x {
        if v > m {
            m = v;
        }
    }
    let mut z = 0f64;
    let mut sx = 0f64;
    let mut sx2 = 0f64;
    let mut n = 0usize;
    for &v in x {
        if v <= NEG / 2.0 {
            continue; // killed by a filter or the mask
        }
        let e = ((v - m) as f64).exp();
        z += e;
        let d = (v - m) as f64;
        sx += e * d;
        sx2 += e * d * d;
        n += 1;
    }
    Stats { m, log_z: z.ln(), sum_x: sx / z.max(f64::EPSILON), sum_x2: sx2 / z.max(f64::EPSILON), n }
}

/// `log_softmax`'s value for one index, given the stats.
pub fn logprob_of(x: f32, s: &Stats) -> f32 {
    (x - s.m) - s.log_z as f32
}

/// The k-th largest value of `x` (k 1-based), ignoring killed entries. Used by top-k and by the
/// `top_logprobs` staging; the device finds the same number with a radix select.
pub fn kth(x: &[f32], k: usize) -> f32 {
    let mut v: Vec<f32> = x.iter().copied().filter(|&v| v > NEG / 2.0).collect();
    v.sort_by(|a, b| b.total_cmp(a));
    v.get(k - 1).copied().unwrap_or(NEG)
}

/// `w / temp`, with killed entries left killed. This is what the chain draws from, and it is exactly
/// the quantity the device kernel holds in its `w` buffer (`(head - max) / temp`), so the two
/// implementations are compared on the same numbers.
pub fn scaled(w: &[f32], temp: f32) -> Vec<f32> {
    if temp <= 0.0 || temp == 1.0 {
        return w.to_vec();
    }
    w.iter()
        .map(|&v| if v <= NEG / 2.0 { NEG } else { v / temp })
        .collect()
}

/// One step of the chain, drawn the device way (a Gumbel race over the survivors, with the stream the
/// device uses). `counts(i)` is how many times token `i` appears in the penalty window;
/// `mask(i) == false` marks a grammar-disallowed token; `step` is the token index within the request,
/// which is what makes the stream reproducible across a rollback.
pub fn sample_gumbel(logits: &[f32], p: &Params, counts: &dyn Fn(usize) -> u32, mask: &dyn Fn(usize) -> bool, step: u32) -> Outcome {
    let mut w: Vec<f32> = logits.to_vec();
    penalise(&mut w, p, counts);
    apply_mask(&mut w, mask);
    filter(&mut w, p);
    let w = scaled(&w, p.temp);
    let s = stats(&w);
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in w.iter().enumerate() {
        if v <= NEG / 2.0 {
            continue;
        }
        let g = if p.temp > 0.0 { gumbel(rand_bits(p.seed, step, i as u32)) } else { 0.0 };
        let c = v + g;
        if c > bv {
            bv = c;
            best = i;
        }
    }
    finish(w, &s, p, best)
}

/// The same distribution drawn the serial way: one uniform, then walk the cumulative sums. This is the
/// fast oracle for the chi-square half of the gate (it hashes one uniform per draw, not one per
/// vocabulary entry), and an independent implementation of the *distribution*, which is what makes it
/// a check on `sample_gumbel` rather than a copy of it.
pub fn sample_cdf(logits: &[f32], p: &Params, counts: &dyn Fn(usize) -> u32, mask: &dyn Fn(usize) -> bool, u: f64) -> Outcome {
    let mut w: Vec<f32> = logits.to_vec();
    penalise(&mut w, p, counts);
    apply_mask(&mut w, mask);
    filter(&mut w, p);
    let w = scaled(&w, p.temp);
    let s = stats(&w);
    let z = s.log_z.exp();
    let mut acc = 0f64;
    let mut pick = 0usize;
    let mut seen = false;
    for (i, &v) in w.iter().enumerate() {
        if v <= NEG / 2.0 {
            continue;
        }
        if !seen {
            // A uniform smaller than the first survivor's mass still has to land somewhere.
            pick = i;
            seen = true;
        }
        acc += ((v - s.m) as f64).exp() / z;
        if acc >= u {
            pick = i;
            break;
        }
    }
    finish(w, &s, p, pick)
}

/// The sampled id's logprob under the chain's final distribution, plus the staged `top_logprobs`
/// pairs (the k highest, descending, with the sampled token added when it is not one of them —
/// llama.cpp's `post_sampling_probs` behaviour, which is what makes `choice.logprob` well defined).
fn finish(w: Vec<f32>, s: &Stats, p: &Params, id: usize) -> Outcome {
    let mut out = Outcome { id, logprob: logprob_of(w[id], s), top: Vec::new() };
    if p.n_probs > 0 {
        out.top = top_pairs(&w, s, p.n_probs);
        if !out.top.iter().any(|(i, _)| *i == id) {
            out.top.push((id, out.logprob));
        }
    }
    out
}

/// Step 1: the penalties, on raw logits, over the penalty window.
pub fn penalise(w: &mut [f32], p: &Params, counts: &dyn Fn(usize) -> u32) {
    if p.penalty_last_n <= 0 || (p.repeat == 1.0 && p.freq == 0.0 && p.present == 0.0) {
        return;
    }
    for (i, v) in w.iter_mut().enumerate() {
        let c = counts(i);
        if c == 0 {
            continue;
        }
        let mut x = *v;
        if x <= 0.0 {
            x *= p.repeat;
        } else {
            x /= p.repeat;
        }
        x -= (c as f32) * p.freq + p.present;
        *v = x;
    }
}

/// Step 2: the grammar mask.
pub fn apply_mask(w: &mut [f32], mask: &dyn Fn(usize) -> bool) {
    for (i, v) in w.iter_mut().enumerate() {
        if !mask(i) {
            *v = NEG;
        }
    }
}

/// Steps 3-6: top-k, typ-p, top-p, min-p, in that order, each over the survivors of the last.
pub fn filter(w: &mut [f32], p: &Params) {
    if p.top_k > 0 {
        let t = kth(w, p.top_k as usize);
        for v in w.iter_mut() {
            if *v < t {
                *v = NEG;
            }
        }
    }
    if p.typ_p < 1.0 {
        let s = stats(w);
        // The surprise of a survivor is -ln pᵢ = ln Z - dᵢ with dᵢ = xᵢ - m, so over the survivors
        //   E   = ln Z - E[d]        and        Var = E[d²] - E[d]²,
        // which is why `stats` returns the probability-weighted moments of the *shifted* logits.
        let mean = s.log_z - s.sum_x;
        let var = (s.sum_x2 - s.sum_x * s.sum_x).max(0.0);
        let tau = p.typ_p as f64 * var.sqrt();
        let before = w.to_vec();
        for (i, v) in w.iter_mut().enumerate() {
            if before[i] <= NEG / 2.0 {
                continue;
            }
            let surprise = s.log_z - (before[i] - s.m) as f64;
            if (surprise - mean).abs() > tau {
                *v = NEG;
            }
        }
        // llama.cpp's typical sampler refuses to empty the candidate set (`llama_sample_typical`:
        // "keep the original distribution if all tokens are filtered out"), so undo it if it happens.
        if w.iter().all(|&v| v <= NEG / 2.0) {
            w.copy_from_slice(&before);
        }
    }
    if p.top_p < 1.0 {
        let s = stats(w);
        let z = s.log_z.exp();
        let mut idx: Vec<usize> = (0..w.len()).filter(|&i| w[i] > NEG / 2.0).collect();
        idx.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
        let mut acc = 0.0f64;
        let mut keep = idx.len();
        for (n, &i) in idx.iter().enumerate() {
            acc += ((w[i] - s.m) as f64).exp() / z;
            if acc >= p.top_p as f64 {
                keep = n + 1;
                break;
            }
        }
        let cut = idx.get(keep - 1).copied();
        if let Some(c) = cut {
            let lim = w[c];
            for v in w.iter_mut() {
                if *v < lim {
                    *v = NEG;
                }
            }
        }
    }
    if p.min_p > 0.0 {
        let s = stats(w);
        let lim = s.m + (p.min_p as f64).ln() as f32;
        for v in w.iter_mut() {
            if *v < lim {
                *v = NEG;
            }
        }
    }
}

/// The `k` highest `(id, logprob)` pairs of the surviving distribution, descending.
pub fn top_pairs(w: &[f32], s: &Stats, k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..w.len()).filter(|&i| w[i] > NEG / 2.0).collect();
    idx.sort_by(|&a, &b| w[b].total_cmp(&w[a]));
    idx.truncate(k);
    idx.into_iter().map(|i| (i, logprob_of(w[i], s))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts_none(_: usize) -> u32 {
        0
    }
    fn allow(_: usize) -> bool {
        true
    }

    #[test]
    fn defaults_are_the_greedy_path() {
        let p = Params::default();
        assert!(is_greedy(&p));
        let logits = vec![0.0f32, 5.0, 1.0, 9.0];
        let o = sample_gumbel(&logits, &p, &counts_none, &allow, 0);
        assert_eq!(o.id, 3, "temperature 0 is an argmax");
        // log p of the argmax of [0,5,1,9] is -ln Z with Z = 1 + e^-4 + e^-8 + e^-9.
        assert!((o.logprob + 0.018596).abs() < 1e-4, "logprob {}", o.logprob);
    }

    #[test]
    fn greedy_is_independent_of_the_step_and_seed() {
        let logits = vec![1.0f32, 2.0, 3.0, 4.0];
        for seed in [0u32, 1, 12345] {
            for step in 0u32..5 {
                let p = Params { seed, ..Params::default() };
                assert_eq!(sample_gumbel(&logits, &p, &counts_none, &allow, step).id, 3);
            }
        }
    }

    #[test]
    fn the_gumbel_draw_matches_the_cdf_draw_in_distribution() {
        // 20 000 draws from a 4-way distribution, both ways, same seed: the counts must agree with
        // the probabilities inside a chi-square that does not reject at 1 %.
        let logits = vec![2.0f32, 0.0, -1.0, -3.0];
        let temp = 1.0f32;
        let p = Params { temp, seed: 7, ..Params::default() };
        let n = 20000usize;
        let mut g = [0usize; 4];
        for step in 0..n as u32 {
            g[sample_gumbel(&logits, &p, &counts_none, &allow, step).id] += 1;
        }
        let mut c = [0usize; 4];
        for k in 0..n {
            let u = ((k as f64) + 0.5) / (n as f64);
            c[sample_cdf(&logits, &p, &counts_none, &allow, u).id] += 1;
        }
        let s = stats(&logits);
        let z = s.log_z.exp();
        let pr: Vec<f64> = logits.iter().map(|&v| ((v - s.m) as f64).exp() / z).collect();
        for i in 0..4 {
            let exp = pr[i] * n as f64;
            for got in [g[i] as f64, c[i] as f64] {
                assert!((got - exp).abs() < 6.0 * exp.sqrt(), "bin {i}: expected {exp}, got {got}");
            }
        }
    }

    #[test]
    fn temperature_sharpens_the_distribution_toward_the_argmax() {
        let logits = vec![1.0f32, 0.0];
        let mut hot = 0;
        for step in 0..2000u32 {
            let p = Params { temp: 0.05, seed: 3, ..Params::default() };
            if sample_gumbel(&logits, &p, &counts_none, &allow, step).id == 0 {
                hot += 1;
            }
        }
        assert!(hot > 1980, "temp 0.05 should almost always take the argmax, got {hot}/2000");
    }

    #[test]
    fn top_k_removes_everything_below_the_kth_logit() {
        let logits: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let p = Params { temp: 1.0, top_k: 3, ..Params::default() };
        for step in 0..500u32 {
            let id = sample_gumbel(&logits, &p, &counts_none, &allow, step).id;
            assert!(id >= 7, "top_k=3 kept {id}");
        }
    }

    #[test]
    fn min_p_is_relative_to_the_largest_surviving_logit() {
        let logits = vec![0.0f32, -2.0, -5.0, -20.0];
        let p = Params { temp: 1.0, min_p: 0.1, ..Params::default() }; // -2.302 cutoff
        for step in 0..500u32 {
            let id = sample_gumbel(&logits, &p, &counts_none, &allow, step).id;
            assert!(id <= 1, "min_p kept {id}");
        }
    }

    #[test]
    fn top_p_keeps_the_smallest_prefix_reaching_the_mass() {
        // p = [0.5, 0.3, 0.15, 0.05] (no ties, so the cut is unambiguous): top_p 0.6 must keep the
        // first two and no more, and 0.95 must keep three — including the third, which is the token
        // right at the boundary.
        let logits: Vec<f32> = [0.5f64, 0.3, 0.15, 0.05].iter().map(|p| p.ln() as f32).collect();
        let p = Params { temp: 1.0, top_p: 0.6, ..Params::default() };
        for step in 0..500u32 {
            let id = sample_gumbel(&logits, &p, &counts_none, &allow, step).id;
            assert!(id <= 1, "top_p=0.6 kept {id}");
        }
        let p = Params { temp: 1.0, top_p: 0.95, ..Params::default() };
        let mut saw2 = false;
        for step in 0..500u32 {
            let id = sample_gumbel(&logits, &p, &counts_none, &allow, step).id;
            if id == 2 {
                saw2 = true;
            }
            assert!(id <= 2, "top_p=0.95 kept {id}");
        }
        assert!(saw2);
    }

    #[test]
    fn typ_p_drops_the_atypical_tail() {
        // A peaked distribution plus one far-out token: locally typical sampling removes the outlier.
        let logits = vec![0.0f32, -0.1, -0.2, -14.0];
        let p = Params { temp: 1.0, typ_p: 0.5, ..Params::default() };
        for step in 0..500u32 {
            let id = sample_gumbel(&logits, &p, &counts_none, &allow, step).id;
            assert!(id < 3, "typ_p kept the outlier {id}");
        }
    }

    #[test]
    fn penalties_are_multiplicative_then_linear_and_windowed() {
        let logits = vec![2.0f32, -2.0];
        // token 0 seen twice, token 1 never: freq 0.5 subtracts 1.0, present 0.5 subtracts 0.5.
        let p = Params { temp: 1.0, penalty_last_n: 8, freq: 0.5, present: 0.5, ..Params::default() };
        let mut w = logits.clone();
        penalise(&mut w, &p, &|i| if i == 0 { 2 } else { 0 });
        assert!((w[0] - (2.0 - 1.0 - 0.5)).abs() < 1e-6, "{w:?}");
        assert_eq!(w[1], -2.0);
        // repeat 2 multiplies a negative logit (the "common fix") and divides a positive one.
        let p = Params { temp: 1.0, penalty_last_n: 8, repeat: 2.0, ..Params::default() };
        let mut w = logits.clone();
        penalise(&mut w, &p, &|_| 1);
        assert!((w[0] - 1.0).abs() < 1e-6);
        assert!((w[1] + 4.0).abs() < 1e-6);
        // Off by default: the same logits with penalty_last_n 0 are untouched.
        let mut w = logits.clone();
        penalise(&mut w, &Params::default(), &|_| 5);
        assert_eq!(w, logits);
    }

    #[test]
    fn the_mask_kills_and_survives_the_chain() {
        let logits = vec![9.0f32, 8.0, 1.0];
        let p = Params { temp: 1.0, ..Params::default() };
        for step in 0..500u32 {
            let id = sample_gumbel(&logits, &p, &counts_none, &|i| i != 0, step).id;
            assert_ne!(id, 0, "the mask let the forbidden token win");
        }
        // A mask that forbids everything is the caller's bug, not a crash: the pick is some id.
        let o = sample_gumbel(&logits, &p, &counts_none, &|_| false, 0);
        assert!(o.id < 3);
    }

    #[test]
    fn staged_logprobs_are_descending_and_include_the_choice() {
        let logits = vec![0.0f32, -1.0, -2.0, -30.0];
        let p = Params { temp: 1.0, n_probs: 3, seed: 11, ..Params::default() };
        let mut saw_chosen_in_list = true;
        for step in 0..200u32 {
            let o = sample_gumbel(&logits, &p, &counts_none, &allow, step);
            assert_eq!(o.top.len(), 3, "{:?}", o.top);
            for w in o.top.windows(2) {
                assert!(w[0].1 >= w[1].1, "not descending: {:?}", o.top);
            }
            assert!((o.top[0].0 != 3) && (o.top[2].0 != 3), "the masked tail leaked: {:?}", o.top);
            saw_chosen_in_list &= o.top.iter().any(|(i, _)| *i == o.id);
            let s = stats(&logits);
            assert!((o.logprob - logprob_of(logits[o.id], &s)).abs() < 1e-5);
        }
        assert!(saw_chosen_in_list, "the sampled token is always among the top 3 of a 3-way head");
    }

    #[test]
    fn json_parsing_uses_the_aliases_and_names_a_bad_field() {
        let j = crate::json::Json::parse(r#"{"temperature":0.7,"top_p":"0.9","n_probs":5,"penalty_freq":0.2}"#).unwrap();
        let p = from_json(&j).unwrap();
        assert_eq!(p.temp, 0.7);
        assert!((p.top_p - 0.9).abs() < 1e-6, "numeric strings are accepted: {}", p.top_p);
        assert_eq!(p.n_probs, 5, "n_probs is the llama.cpp alias for top_logprobs");
        assert_eq!(p.freq, 0.2);
        assert!(from_json(&crate::json::Json::parse(r#"{"top_p":1.5}"#).unwrap()).is_err());
        assert!(from_json(&crate::json::Json::parse(r#"{"frequency_penalty":9}"#).unwrap()).is_err());
        assert!(from_json(&crate::json::Json::parse(r#"{"top_p":"x"}"#).unwrap()).is_err());
        // Unknown fields are ignored, and a repeat_last_n of -1 means "as long as it gets".
        let p = from_json(&crate::json::Json::parse(r#"{"repeat_last_n":-1,"web_search_options":{}}"#).unwrap()).unwrap();
        assert_eq!(p.penalty_last_n, MAX_PENALTY_WINDOW);
        assert!(is_greedy(&Params::default()));
        assert!(!is_greedy(&p));
    }

    #[test]
    fn the_stream_is_a_function_of_seed_step_index_only() {
        assert_eq!(rand_bits(1, 2, 3), rand_bits(1, 2, 3));
        assert_ne!(rand_bits(1, 2, 3), rand_bits(1, 2, 4));
        assert_ne!(rand_bits(1, 2, 3), rand_bits(1, 3, 3));
        assert_ne!(rand_bits(1, 2, 3), rand_bits(2, 2, 3));
        for bits in [0u32, u32::MAX, 1, 12345] {
            let u = uniform(bits);
            assert!(u > 0.0 && u < 1.0, "{u}");
            assert!(gumbel(bits).is_finite(), "{bits} -> {}", gumbel(bits));
        }
        // Roughly uniform: the mean of a uniform over 2^32 is 0.5.
        let s: f64 = (0..20000u32).map(|i| uniform(rand_bits(9, 4, i)) as f64).sum();
        assert!((s / 20000.0 - 0.5).abs() < 0.01);
    }
}
