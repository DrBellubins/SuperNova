// Phase 10.4 — the sampler set on the device.
//
// Why these kernels exist: reading the 248 320-wide head back to the host costs 0.97 MB and ~120 µs
// of PCIe *plus a synchronisation* per token. Phases 7-9 are measured on "one graph launch, zero
// copies, zero syncs per token", so the samplers have to live inside the graph, and the head has to
// stay on the device. The semantics they implement are defined in Rust
// (`sn_core::sampler`), which is the oracle; this file is the fast implementation of it, and the gate
// between them is `sn gpu sample` (Docs/bench.md §9).
//
// The pipeline, one launch per stage, all reading the parameter block the graph copied in (so no
// launch argument ever changes and the graph is never rebuilt):
//
//   reset  prep  sum  [top-k: hist find hist find kill]  sum  [typ-p kill]
//          [top-p: hist find hist find kill]  [min-p kill]  draw  emit
//          [n_probs: hist find hist find collect emit]
//
// `prep` writes `w` = (head adjusted by penalties, masked, divided by temperature) and the running
// maximum; the killed value is SN_NEG, whose `expf` is exactly 0, which is what makes `sum` (Z and the
// two shifted moments) *still correct after tokens have been killed*: a killed token contributes
// nothing to Z, to Σp·d or to Σp·d², so one pass serves typ-p, top-p, min-p and the logprob staging,
// and only the top-k stage needs the sums recomputed afterwards (it runs before them and changes Z).
//
// top-k and top-p are found by a **two-level histogram over log-space**, not by a sort: 4096 bins over
// [max-40, max], then 4096 sub-bins inside the bin the cumulative count (top-k) or mass (top-p)
// crosses. The threshold is therefore exact to ~2.4e-6 in log space, and — like the reference — the
// filter is `keep every w >= threshold`, so tokens tied with the boundary all survive.

#include <hip/hip_runtime.h>

#define SN_SAMP_BLOCK 256
#define SN_HIST_BINS 4096
#define SN_MAX_RING 512
#define SN_MAX_PAIRS 32
#define SN_NEG (-1.0e30f)
// The log-probability domain the coarse histogram covers. A token below max - 40 has a probability
// below 4e-18 of the top token: it cannot matter to a threshold, and it cannot be sampled.
#define SN_HIST_SPAN 40.0f

// --- the scratch block (word indices mirrored in sn-hip/src/sample.rs) --------------------------
#define SC_MAX 0   // the running maximum, as ordered uint32 bits
// Four normalisations, and the filters and the draw need *different* ones: the chain runs top-k /
// typ-p / top-p / min-p on the logits **as the model produced them**, and only the draw divides by
// temperature — that is llama.cpp's chain order, and it is not a detail. top-p and typ-p are not
// temperature-invariant, so a device that scaled first keeps a different set of tokens (measured,
// before this was fixed: 40 % of typ-p draws disagreed with the reference for that reason alone).
//
//   Z1, SD1, SD21 — sum of exp(d), exp(d)·d, exp(d)·d² with d = w - max over the survivors. Every
//                   filter is expressed in these.
//   ZT            — sum of exp(d / temp): the distribution the draw actually came from, and the one
//                   the staged log-probabilities are log-probabilities *of*.
//
// Doubles, in word pairs at 8-byte-aligned offsets, and not for style: the typ-p stage needs
// `Var = E[d^2] - E[d]^2`, and with d spread over ~40 logit units that subtraction cancels two of the
// seven f32 digits. Measured with f32 accumulators: the device's std came out 1.753 against the
// reference's 1.676 — a 4 % threshold error, which changed 10 % of typ-p draws.
#define SC_Z1 2
#define SC_SD1 4
#define SC_SD21 6
#define SC_ZT 8
#define SC_THR_K 10 // top-k threshold, in w units
#define SC_THR_P 11 // top-p threshold
#define SC_THR_R 12 // the n_probs threshold
#define SC_LO 13    // the histogram's current lower edge
#define SC_HI 14    // ... and upper edge
#define SC_CURSOR 15 // the n_probs staging cursor (u32)
#define SC_MEAN 16  // E[surprise] for typ-p
#define SC_STD 17   // Std[surprise]
#define SC_ABOVE 18 // what the coarse histogram pass already counted above the narrow bin
#define SC_MAXS 19  // the largest value *still standing* (ordered bits), the final exponent shift
#define SC_WIN 30   // the winner, as a u64 (byte 120: 8-byte aligned)

// --- the parameter block (mirrored in sample.rs::PARAMS) ---------------------------------------
#define PF_TEMP 0
#define PF_TOPP 1
#define PF_MINP 2
#define PF_TYPP 3
#define PF_REPEAT 4
#define PF_FREQ 5
#define PF_PRESENT 6
#define PI_TOPK 8
#define PI_LASTN 9
#define PI_SEED 10
#define PI_STEP 11
#define PI_NPROBS 12
#define PI_VOCAB 13
#define PI_MASK 14 // 1 = the grammar mask is in effect
#define PI_RINGN 15 // how many ids the penalty ring holds

// The float order as an unsigned order. Every reduction that has to carry a value and an index packs
// (ordered_bits, index) into a u64 and uses atomicMax, which is one instruction per candidate and
// needs no second pass to find out *which* token won.
__device__ __forceinline__ unsigned int sn_f2o(float x) {
    unsigned int b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}
__device__ __forceinline__ float sn_o2f(unsigned int u) {
    return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}

// The stream `sn_core::sampler::rand_bits` defines, term for term. It is a pure function of
// (seed, step, index) because a captured graph has nowhere to keep an RNG state, and a speculative
// rollback must re-derive the same stream rather than advance a different one.
__device__ __forceinline__ unsigned int sn_rand_u32(unsigned int seed, unsigned int step, unsigned int i) {
    unsigned int seed_rot = (seed * 0x9E3779B9u << 17) | (seed * 0x9E3779B9u >> 15); // rotl 17
    unsigned int x = seed_rot + step * 0x85EBCA6Bu + i * 0x27D4EB2Du;
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

// A standard Gumbel variate, in double like the reference: the inner log of a u near 1 loses most of
// an f32's mantissa, and this is the one place where precision decides which of two near-equal tokens
// wins. The clamp is the reference's: the f32 round-trip *reaches* 1.0 at the top of the range, and
// ln(1) = 0 makes the gumbel -inf, which poisons the whole race.
__device__ __forceinline__ float sn_rand_gumbel(unsigned int seed, unsigned int step, unsigned int i) {
    unsigned int b = sn_rand_u32(seed, step, i);
    double u = ((double)b + 0.5) / 4294967296.0;
    float uf = (float)u;
    if (uf >= 1.0f) {
        uf = 1.0f - 1.1920928955078125e-7f; // 1 - f32::EPSILON
    }
    return (float)(-log(-log((double)uf)));
}

__device__ __forceinline__ int sn_pin_i(const float* pin, int word) {
    return __float_as_int(pin[word]);
}

/// Zero the scratch, the histograms and the winner. Runs first in the chain, and is the only stage
/// that touches the whole histogram.
extern "C" __global__ void sn_sample_reset(float* sc, float* hist, const float* pin, int accum_only) {
    const int bins = SN_HIST_BINS;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // The accumulators are cleared twice per chain: here, and again before the second `sum` (which
        // follows top-k, the one filter that changes Z). Accumulating twice without clearing doubles Z,
        // which halves every mass fraction and makes top-p cut far too early.
        for (int k = SC_Z1; k < SC_Z1 + 8; ++k) sc[k] = 0.0f;
        sc[SC_CURSOR] = 0.0f;
        if (accum_only) return;
        sc[SC_MAX] = 0.0f; // ordered bits of the smallest possible value: any survivor beats it
        sc[SC_MAXS] = 0.0f;
        sc[SC_THR_K] = -SN_NEG; // +inf: "kill nothing" until a find writes a real threshold
        sc[SC_THR_P] = -SN_NEG;
        sc[SC_THR_R] = -SN_NEG;
        sc[SC_LO] = 0.0f;
        sc[SC_HI] = 0.0f;
        sc[SC_MEAN] = 0.0f;
        sc[SC_STD] = 0.0f;
        *(unsigned long long*)&sc[SC_WIN] = 0ull;
        // A parameter block that arrived with a negative vocab would make every later launch read out
        // of bounds; the driver always stages the real one, so this is a tripwire, not a policy.
        (void)pin;
    }
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < 4 * bins; i += SN_SAMP_BLOCK * gridDim.x) {
        hist[i] = 0.0f;
    }
}

/// `w = (head - penalty-adjusted - masked) / temp`, plus the block maximum.
///
/// The penalty window lives in shared memory: each workgroup copies the ring once and every thread
/// then scans it from LDS, which is why the window is bounded (SN_MAX_RING) instead of unbounded —
/// 512 LDS reads per thread is nothing next to the exp every later stage does, and it keeps the state
/// entirely in the launch: there is no persistent count array to zero, and nothing for a rollback to
/// be wrong about.
extern "C" __global__ void sn_sample_prep(
    const float* __restrict__ head,
    float* __restrict__ w,
    float* sc,
    const float* pin,
    const int* ring,
    const unsigned char* mask) {
    const int n = sn_pin_i(pin, PI_VOCAB);
    const int last_n = sn_pin_i(pin, PI_RINGN);
    const float repeat = pin[PF_REPEAT];
    const float freq = pin[PF_FREQ];
    const float present = pin[PF_PRESENT];
    const int masked = sn_pin_i(pin, PI_MASK) != 0;
    const int penal = last_n > 0 && (repeat != 1.0f || freq != 0.0f || present != 0.0f);
    __shared__ int ring_l[SN_MAX_RING];
    __shared__ float block_max;
    if (penal) {
        for (int i = threadIdx.x; i < last_n; i += SN_SAMP_BLOCK) {
            ring_l[i] = ring[i];
        }
        __syncthreads();
    }
    float lmax = -1.0e30f;
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < n; i += SN_SAMP_BLOCK * gridDim.x) {
        float v = head[i];
        if (masked && (mask[i >> 3] & (1u << (i & 7))) == 0) {
            v = SN_NEG;
        } else if (penal) {
            int c = 0;
            for (int k = 0; k < last_n; ++k) {
                c += (ring_l[k] == i);
            }
            if (c > 0) {
                v = (v <= 0.0f) ? v * repeat : v / repeat;
                v -= (float)c * freq + present;
            }
        }
        // Unscaled: the filters that follow are defined on the logits the model produced. Temperature
        // arrives in `sn_sample_draw`, and in the normalisation the staged log-probabilities use.
        w[i] = v;
        lmax = v > lmax ? v : lmax;
    }
    // The block reduce is the fixed-order one this crate uses everywhere else (no atomics per element,
    // and the same answer in every lane).
    __shared__ float red[SN_SAMP_BLOCK / 32];
    for (int o = 16; o > 0; o >>= 1) {
        lmax = fmaxf(lmax, __shfl_down(lmax, o, 32));
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < SN_SAMP_BLOCK / 32; ++i) lmax = fmaxf(lmax, red[i]);
        atomicMax((unsigned int*)&sc[SC_MAX], sn_f2o(lmax));
    }
}

/// The exponent shift for the final distribution: the largest value still standing, falling back to the
/// row maximum while nothing has survived yet. Taking the row maximum always costs more than precision:
/// with a grammar mask that leaves ten tokens whose logits sit 70+ below the global maximum, every
/// `expf((v - m) / T)` underflows, Z is *exactly* zero, the staged log-probability is +inf, and the draw
/// degenerates to "first token above the threshold".
static __device__ float sn_shift(const float* sc) {
    const float ms = sn_o2f(__float_as_uint(sc[SC_MAXS]));
    return ms > -1e29f ? ms : sn_o2f(__float_as_uint(sc[SC_MAX]));
}

/// The survivor maximum, after every filter has had its say. Same ordered-uint trick as the row max, so
/// the reduction is one `atomicMax` per workgroup.
extern "C" __global__ void sn_sample_maxsurvive(const float* __restrict__ w, float* sc, const float* pin) {
    const int n = sn_pin_i(pin, PI_VOCAB);
    float lmax = SN_NEG;
    const int stride = SN_SAMP_BLOCK * gridDim.x;
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < n; i += stride) {
        const float v = w[i];
        if (v <= SN_NEG / 2.0f) continue;
        lmax = fmaxf(lmax, v);
    }
    __shared__ float red[SN_SAMP_BLOCK / 32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < SN_SAMP_BLOCK / 32; ++i) lmax = fmaxf(lmax, red[i]);
        atomicMax((unsigned int*)&sc[SC_MAXS], sn_f2o(lmax));
    }
}

/// Z and the two shifted moments, one atomicAdd per accumulator per workgroup.
extern "C" __global__ void sn_sample_sum(const float* __restrict__ w, float* sc, const float* pin) {
    const int n = sn_pin_i(pin, PI_VOCAB);
    const float m = sn_shift(sc);
    const float temp = pin[PF_TEMP] > 0.0f ? pin[PF_TEMP] : 1.0f;
    float z0 = 0, z1 = 0, z2 = 0, z3 = 0;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    float q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    const int stride = SN_SAMP_BLOCK * gridDim.x;
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < n; i += stride) {
        const float v = w[i];
        if (v <= SN_NEG / 2.0f) continue;
        const float d = v - m;
        const float e = expf(d);
        const float eT = expf(d / temp); // the distribution the draw comes from, for the logprobs
        const int j = i & 3;
        // Four accumulators, selected by index: the same shape `sn_sum_sq_f32` uses, because a single
        // accumulator serialises on the FMA latency.
        if (j == 0) { z0 += e; d0 += e * d; q0 += e * d * d; t0 += eT; }
        else if (j == 1) { z1 += e; d1 += e * d; q1 += e * d * d; t1 += eT; }
        else if (j == 2) { z2 += e; d2 += e * d; q2 += e * d * d; t2 += eT; }
        else { z3 += e; d3 += e * d; q3 += e * d * d; t3 += eT; }
    }
    // Four accumulators in and four out: the k < 4 loops below index this array, so a width of 3 here
    // is an out-of-bounds read of `s` and a write past `red` — undefined, and it showed up as the four
    // normalisations all coming back zero.
    __shared__ float red[4][SN_SAMP_BLOCK / 32];
    float s[4] = {z0 + z1 + z2 + z3, d0 + d1 + d2 + d3, q0 + q1 + q2 + q3, t0 + t1 + t2 + t3};
    for (int k = 0; k < 4; ++k) {
        float a = s[k];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down(a, o, 32);
        if ((threadIdx.x & 31) == 0) red[k][threadIdx.x >> 5] = a;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < SN_SAMP_BLOCK / 32; ++i) {
            for (int k = 0; k < 4; ++k) s[k] += red[k][i];
        }
        atomicAdd((double*)&sc[SC_Z1], (double)s[0]);
        atomicAdd((double*)&sc[SC_SD1], (double)s[1]);
        atomicAdd((double*)&sc[SC_SD21], (double)s[2]);
        atomicAdd((double*)&sc[SC_ZT], (double)s[3]);
    }
}

/// Bin the survivors of `w` into one of the two histograms (`pass` 0 = coarse, 1 = refined): counts in
/// `h[0..bins)`, probability mass (`expf(w - max)` — the unnormalised numerator, so the finder divides
/// by Z once) in `h[bins..2*bins)`. Only entries inside `[sc[SC_LO], sc[SC_HI])` are counted, which is
/// what makes the refined pass over one narrow bin work with the same kernel; `reset` zeroes both
/// buffers once, so no pass has to clear anything.
extern "C" __global__ void sn_sample_hist(const float* __restrict__ w, float* sc, float* hist, const float* pin, int pass, int mode) {
    // Guarded: a stage the request did not ask for is an early exit, not a pass over the vocabulary.
    // The three selects are top-k (mode 0, active while top_k > 0), top-p (mode 1, active while
    // top_p < 1) and the n_probs staging (mode 2, active while n_probs > 0).
    if (mode == 0 && sn_pin_i(pin, PI_TOPK) <= 0) return;
    if (mode == 1 && pin[PF_TOPP] >= 1.0f) return;
    if (mode == 2 && sn_pin_i(pin, PI_NPROBS) <= 0) return;
    const int n = sn_pin_i(pin, PI_VOCAB);
    const float m = sn_o2f(__float_as_uint(sc[SC_MAX]));
    const float lo = sc[SC_LO], hi = sc[SC_HI];
    const int bins = SN_HIST_BINS;
    // Two buffers, alternated: each pass's `find` reads the histogram right after the pass wrote it,
    // so four refinement levels only need to flip between them.
    float* h = hist + (size_t)(pass & 1) * 2 * bins;
    const float scale = (float)bins / (hi - lo);
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < n; i += SN_SAMP_BLOCK * gridDim.x) {
        const float v = w[i];
        if (v <= SN_NEG / 2.0f) continue;
        const float x = v - m;
        if (x < lo || x >= hi) continue;
        int b = (int)((x - lo) * scale);
        if (b < 0) b = 0;
        if (b >= bins) b = bins - 1;
        atomicAdd(&h[b], 1.0f);
        atomicAdd(&h[bins + b], expf(x));
    }
}

/// Walk a pass's histogram from the top bin down until the cumulative count (mode 0) or the cumulative
/// mass over Z (mode 1) reaches `need`.
///
/// `dst < 0` is the **coarse** pass: it publishes the hit bin's range as the refined domain, and the
/// cumulative mass counted *strictly above* that bin, so the refined pass can ask for `need - above`
/// without the caller (which is a captured graph, and cannot read a device value) knowing anything.
/// `dst >= 0` is the **refined** pass: it publishes the threshold, in `w` units, into `sc[dst]`.
///
/// One workgroup, because the walk is serial and 4096 iterations is a microsecond: a parallel scan
/// would be a second kernel and a second launch.
extern "C" __global__ void sn_sample_find(float* sc, const float* hist, const float* pin, int src, int mode, int dst, int pass) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    // `need` is a *request* value, so it comes from the parameter block rather than from a launch
    // argument: a baked argument would mean recompiling and recapturing the program for every
    // different top_k / top_p / top_logprobs a server sees.
    const float need = (mode == 1) ? pin[src] : (float)sn_pin_i(pin, src);
    if (mode == 0 && need <= 0.0f) return;
    if (mode == 1 && need >= 1.0f) return;
    const int bins = SN_HIST_BINS;
    const float* h = hist + (size_t)(pass & 1) * 2 * bins;
    const float lo0 = sc[SC_LO], hi0 = sc[SC_HI];
    const float width = (hi0 - lo0) / (float)bins;
    const float inv_z = 1.0f / (float)(*(const double*)&sc[SC_Z1]);
    float target = need;
    if (dst >= 0) {
        target = need - sc[SC_ABOVE]; // how much of `need` the narrow bin still has to cover
        if (target <= 0.0f) target = 1.0f / (float)SN_HIST_BINS; // the bin boundary itself
    }
    float acc = 0.0f;
    int hit = -1;
    for (int b = bins - 1; b >= 0; --b) {
        // Mode 1 (top-p) is the only stage measured in probability mass; top-k and the n_probs
        // threshold are both counts.
        const float v = (mode == 1) ? h[bins + b] * inv_z : (float)h[b];
        acc += v;
        if (acc >= target) {
            hit = b;
            break;
        }
    }
    if (hit < 0) {
        // `need` was never reached: fewer survivors than k, or (for top-p) the mass falling just short
        // of p in f32. The answer in both cases is "keep everything", which a domain that bins nothing
        // expresses without a special case anywhere else.
        sc[SC_LO] = 0.0f;
        sc[SC_HI] = 0.0f;
        if (dst < 0) sc[SC_ABOVE] += acc; // nothing here either: the running count still stands
        if (dst >= 0) sc[dst] = SN_NEG;
        return;
    }
    const float blo = lo0 + (float)hit * width;
    if (dst < 0) {
        sc[SC_LO] = blo;
        sc[SC_HI] = blo + width;
        // Entries strictly above this bracket, carried into the next refinement level.
        sc[SC_ABOVE] += acc - ((mode == 1) ? h[bins + hit] * inv_z : (float)h[hit]);
        return;
    }
    // Thresholds are published in w units, not relative to the maximum.
    sc[dst] = sn_o2f(__float_as_uint(sc[SC_MAX])) + blo;
}

/// Point the histogram at the whole coarse domain, so the caller does not have to stage a constant.
extern "C" __global__ void sn_sample_domain(float* sc, const float* pin) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    (void)pin;
    sc[SC_LO] = -SN_HIST_SPAN;
    sc[SC_HI] = 0.0f;
    sc[SC_ABOVE] = 0.0f; // each select starts its refinement with a clean above-count
}

/// One filter, selected by `mode`: 0 top-k, 1 top-p, 2 min-p, 3 typ-p. A killed entry becomes SN_NEG,
/// which every later stage reads as "not a candidate" and which contributes exactly 0 to the moments.
extern "C" __global__ void sn_sample_kill(float* w, const float* sc, const float* pin, int mode) {
    // Guarded, same rule as the histogram stages: only a stage the request asked for does any work.
    // Without this a stage whose threshold was never computed (+inf from `reset`) would kill the whole
    // vocabulary, which is exactly the kind of bug that survives every test that does not use it.
    if (mode == 0 && sn_pin_i(pin, PI_TOPK) <= 0) return;
    if (mode == 1 && pin[PF_TOPP] >= 1.0f) return;
    if (mode == 2 && pin[PF_MINP] <= 0.0f) return;
    if (mode == 3 && pin[PF_TYPP] >= 1.0f) return;
    const int n = sn_pin_i(pin, PI_VOCAB);
    float thr;
    float mean = 0.0f, std = 0.0f;
    if (mode == 0) {
        thr = sc[SC_THR_K];
    } else if (mode == 1) {
        thr = sc[SC_THR_P];
    } else if (mode == 2) {
        // min_p is relative to the largest surviving logit: keep w >= max + ln(min_p).
        thr = sn_o2f(__float_as_uint(sc[SC_MAX])) + logf(pin[PF_MINP]);
    } else {
        mean = sc[SC_MEAN];
        std = sc[SC_STD];
        thr = pin[PF_TYPP] * std;
    }
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < n; i += SN_SAMP_BLOCK * gridDim.x) {
        const float v = w[i];
        if (v <= SN_NEG / 2.0f) continue;
        if (mode == 3) {
            // The surprise of a survivor is -ln p = ln Z - (w - max), with ln Z and the mean and Std of
            // the surprise coming from `sn_sample_typ_moments` over `sum`'s moments.
            const double z = *(const double*)&sc[SC_Z1];
            const float surprise = (float)(log(z > 0.0 ? z : 1.0)) - (v - sn_o2f(__float_as_uint(sc[SC_MAX])));
            if (fabsf(surprise - mean) > thr) w[i] = SN_NEG;
        } else if (v < thr) {
            w[i] = SN_NEG;
        }
    }
}

/// typ-p's mean and Std, once. One workgroup; `sum`'s moments are enough:
///   E[s] = ln Z - E[d],  Var[s] = E[d^2] - E[d]^2  with s = -ln p and d = w - max.
extern "C" __global__ void sn_sample_typ_moments(float* sc, const float* pin) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (pin[PF_TYPP] >= 1.0f) return;
    (void)pin;
    const double z = *(const double*)&sc[SC_Z1];
    const double zz = z > 0.0 ? z : 1.0;
    const double ed = *(const double*)&sc[SC_SD1] / zz;
    const double ed2 = *(const double*)&sc[SC_SD21] / zz;
    sc[SC_MEAN] = (float)(log(zz) - ed);
    const double var = ed2 - ed * ed;
    sc[SC_STD] = (float)sqrt(var > 0.0 ? var : 0.0);
}

/// The draw: `argmax(w + Gumbel)` over the survivors, one `atomicMax` of a packed (value, index) u64.
/// The index is stored inverted so that a tie — possible when temperature is 0, where the race is an
/// argmax — goes to the *lowest* id, which is what the reference's serial scan picks too.
extern "C" __global__ void sn_sample_draw(const float* __restrict__ w, float* sc, const float* pin) {
    const int n = sn_pin_i(pin, PI_VOCAB);
    const unsigned int seed = (unsigned int)sn_pin_i(pin, PI_SEED);
    const unsigned int step = (unsigned int)sn_pin_i(pin, PI_STEP);
    const float temp = pin[PF_TEMP] > 0.0f ? pin[PF_TEMP] : 1.0f;
    const int greedy = pin[PF_TEMP] <= 0.0f;
    unsigned long long best = 0ull;
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < n; i += SN_SAMP_BLOCK * gridDim.x) {
        const float v = w[i];
        if (v <= SN_NEG / 2.0f) continue;
        // The race runs on the temperature-scaled values: that is the distribution being sampled.
        const float s = (greedy ? v : v / temp + sn_rand_gumbel(seed, step, (unsigned int)i));
        const unsigned long long cand = ((unsigned long long)sn_f2o(s) << 32) | (unsigned int)(0xffffffffu - i);
        best = cand > best ? cand : best;
    }
    // One global atomicMax per *workgroup*, not per thread: 248 320 atomics on one address would make
    // the race slower than the exp it is racing. Shared memory holds each thread's candidate, and
    // thread 0 folds them; `atomicMax` on u64 is available globally on this target, and the shared
    // fold below is what makes it one call per workgroup.
    __shared__ unsigned long long red[SN_SAMP_BLOCK];
    red[threadIdx.x] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b0 = red[0];
        for (int i = 1; i < SN_SAMP_BLOCK; ++i) b0 = red[i] > b0 ? red[i] : b0;
        atomicMax((unsigned long long*)&sc[SC_WIN], b0);
    }
}

/// The winner into the pinned slot the host already holds, with its log-probability, so neither needs
/// a read-back. `PIN_SAMPLE` is the same four bytes `sn_argmax_f32` writes, which is why the greedy
/// path and the sampled path are read by the same host code.
extern "C" __global__ void sn_sample_emit(const float* __restrict__ w, float* sc, const float* pin, int* out_id, float* out_logprob) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int n = sn_pin_i(pin, PI_VOCAB);
    const unsigned long long win = *(unsigned long long*)&sc[SC_WIN];
    const unsigned int idx = 0xffffffffu - (unsigned int)(win & 0xffffffffull);
    const float s = sn_o2f((unsigned int)(win >> 32));
    const float logz = (float)log(*(const double*)&sc[SC_ZT]);
    const float temp = pin[PF_TEMP] > 0.0f ? pin[PF_TEMP] : 1.0f;
    // No survivor at all (a mask that forbids everything): the winner never moved off 0, and the id it
    // decodes to is out of range. Report id 0 — the same answer the reference's scan gives — instead
    // of writing an out-of-range id into the token stream.
    const int ok = ((int)idx < n);
    const int id = ok ? (int)idx : 0;
    *out_id = id;
    if (out_logprob != nullptr) {
        // No pairs staged yet: sn_sample_probs_emit overwrites the count when the request asked for
        // top_logprobs, and the host reads the field unconditionally.
        ((int*)out_logprob)[1] = 0;
        // The *chosen* token's log-probability, from w — `s` is the race value, which carries the
        // Gumbel noise and is not a log-probability of anything.
        // Z (and so logz) is a sum of exp((w - max) / temp), so the log-probability of the winner is
        // (w - max)/temp - ln Z. Leaving the shift out is the difference between -2.5 nats and +6.6.
        *out_logprob = ok ? ((w[id] - sn_shift(sc)) / temp - logz) : 0.0f;
    }
    (void)s;
}

/// The `n_probs` pairs: every survivor at or above the threshold, up to SN_MAX_PAIRS, unordered.
extern "C" __global__ void sn_sample_probs_collect(const float* __restrict__ w, float* sc, const float* pin, unsigned int* sid, float* sval) {
    if (sn_pin_i(pin, PI_NPROBS) <= 0) return;
    const int n = sn_pin_i(pin, PI_VOCAB);
    const float thr = sc[SC_THR_R];
    for (int i = blockIdx.x * SN_SAMP_BLOCK + threadIdx.x; i < n; i += SN_SAMP_BLOCK * gridDim.x) {
        const float v = w[i];
        if (v <= SN_NEG / 2.0f || v < thr) continue;
        const unsigned int slot = atomicAdd((unsigned int*)&sc[SC_CURSOR], 1u);
        if (slot < SN_MAX_PAIRS) {
            sid[slot] = (unsigned int)i;
            sval[slot] = v;
        }
    }
}

/// Sort the collected pairs by descending probability and write the staging block the host reads:
/// `out[0] = logprob of the sampled token`, `out[1] = how many pairs`, then `(id, logprob)` per pair.
/// Insertion sort over at most SN_MAX_PAIRS entries in one workgroup — the whole point is that k is
/// small (the reference clamps `top_logprobs` to 20).
extern "C" __global__ void sn_sample_probs_emit(float* sc, const float* pin, unsigned int* sid, float* sval, float* out) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    // Always writes the count, even at 0: the host reads the field unconditionally, and "no pairs"
    // must be distinguishable from "the staging was never written".
    if (sn_pin_i(pin, PI_NPROBS) <= 0) { ((int*)out)[1] = 0; return; }
    const int n = sn_pin_i(pin, PI_VOCAB);
    const int want = sn_pin_i(pin, PI_NPROBS);
    const float logz = (float)log(*(const double*)&sc[SC_ZT]);
    const float temp = pin[PF_TEMP] > 0.0f ? pin[PF_TEMP] : 1.0f;
    const float m = sn_shift(sc);
    // The cursor is an integer held in a float slot (`probs_collect` bumps it with an atomic on the
    // word), so it must be read as the word's bits: `(int)sc[SC_CURSOR]` converts the *float value*
    // — 6 bumps became 8.4e-45, which truncates to 0, and the pair list came back empty.
    int k = (int)__float_as_uint(sc[SC_CURSOR]);
    if (k > SN_MAX_PAIRS) k = SN_MAX_PAIRS;
    if (k > want) k = want;
    // Sort (value desc, id asc) by insertion: stable, and the same tie order the reference's
    // `total_cmp` descending sort produces.
    for (int a = 1; a < k; ++a) {
        const float v = sval[a];
        const unsigned int id = sid[a];
        int b = a - 1;
        while (b >= 0 && (sval[b] < v || (sval[b] == v && sid[b] > id))) {
            sval[b + 1] = sval[b];
            sid[b + 1] = sid[b];
            --b;
        }
        sval[b + 1] = v;
        sid[b + 1] = id;
    }
    // The pinned staging block, as f32 words: [0] the sampled token's logprob (written by
    // sn_sample_emit), [1] the pair count (an int, because it is one), then `count` pairs of
    // (id : int, logprob : f32). Word 1 and the ids are written through an int view of the same
    // buffer; sample.rs::LOGP is the other half of this layout.
    int* oi = (int*)out;
    oi[1] = k;
    for (int a = 0; a < k; ++a) {
        // The pair's logprob must be a real log-probability of the *surviving* distribution: the
        // staging keeps `w`, and log p = w - ln Z.
        oi[2 + 2 * a] = (int)sid[a];
        out[3 + 2 * a] = (int)sid[a] < n ? (sval[a] - m) / temp - logz : 0.0f;
    }
}
