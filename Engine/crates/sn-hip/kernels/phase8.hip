// SuperNova's Phase 8 kernel image: the prefill fast path (design-plan §7 Phase 8).
//
// Everything here is the same arithmetic as §2, expressed for a **chunk of T tokens** instead of
// one. The matmuls are Phase 5's tiled GEMMs (they already take T), the pointwise steps are Phase
// 4's kernels (they already take per-token strides), so what this image adds is the handful of
// kernels that were written one-token-at-a-time because that is all a decode step has:
//
//   sn_row_gather_q4_k_rows    T embedding rows
//   sn_qk_head_norm_rows_f32   the per-head Q/K norm over T tokens
//   sn_kv_append_rows          append T rows to one sequence's KV region
//   sn_attn_prefill_f32        causal attention for T queries against prefix + themselves
//   sn_gdn_conv_silu_rows      the causal depthwise conv over T tokens, conv state carried
//   sn_gdn_l2norm_rows         the GDN q/k L2 norm over T tokens
//   sn_gdn_chunk_norm_f32      the delta rule over T tokens with the state in registers, plus the
//                              per-head gated norm (§2.4)
//
// Two things are deliberately *not* different from the decode path: the arithmetic order (§2.4's
// decay -> predict -> write -> read, the two 1/sqrt(128) factors, the 1e-6 epsilons) and the
// buffer conventions (activations are token-major, element (feature i, token t) at `t*ld + i`,
// which is what phase5.hip's GEMM already reads and writes; caches are exactly `cache.rs`'s rows).
// Those two facts are why the Phase 8 gate - "output still matching the naive path" - is a
// same-mathematics comparison rather than a hope.
//
// The chunked GDN kernel keeps the per-chunk state in the registers of a lane group (the same
// shape `sn_gdn_decode_norm_f32` uses) and runs the recurrence across the chunk: the state is
// read once per chunk instead of once per token, which is 88 MB per execution per sequence
// (§3) either way, but paid once per 512 tokens instead of 512 times. The UT-transform form the
// plan names is a further parallelisation of the same equation, not a different one; see
// Docs/bench.md §7 for what the sequential chunk costs measured on this card.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Workgroup size for the gather / append / norm kernels in this image (see phase4/6: the Rust
// launch size and this #define must agree; Tools/build-kernels.sh records it in the .meta).
#define SN_BLOCK 256

#define SN_KV_F16 0
#define SN_KV_Q8_0 1
#define SN_KV_Q4_0 2
#define SN_QBLOCK 32
#define SN_QK_K 256
#define SN_Q4K_BLOCK 144

/// Query tokens per prefill-attention workgroup: one wavefront per query row. The K/V tile is read
/// once for all of them, which is the whole point - the traffic per cached token falls as this
/// grows (Docs/bench.md §7.3 measures the slope).
#define SN_APQ 16
#define SN_ATTN_BLOCK (SN_APQ * 32)

/// Cached tokens per K/V tile in `sn_attn_prefill_f32`. One tile is SN_KVT * 256 floats (16 KB),
/// reused for K and then for V, which keeps the static shared footprint under the 48 KB default.
#define SN_KVT 16

/// Lanes holding one GDN state row, and wavefronts per l2norm workgroup (one head block each).
#define SN_GDN_LANES 4
#define SN_L2_WPB 8
/// Values of one attention head per lane (d_head = 256 over a 32-lane wavefront).
#define SN_ADIM 8

// ----------------------------------------------------------------------------------------------
// helpers (duplicated from phase6.hip on purpose: each image is its own translation unit)
// ----------------------------------------------------------------------------------------------

__device__ __forceinline__ float sn8_ld_f16(const unsigned char* p) {
    unsigned short h;
    __builtin_memcpy(&h, p, 2);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ void sn8_st_f16(unsigned char* p, float v) {
    const __half h = __float2half(v);
    unsigned short bits;
    __builtin_memcpy(&bits, &h, 2);
    p[0] = (unsigned char)(bits & 0xFF);
    p[1] = (unsigned char)(bits >> 8);
}

__device__ __forceinline__ float sn8_wave_sum(float v) {
    // A mask naming inactive lanes hangs gfx1102 (Docs/bench.md, Phase 5).
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffffffffffull, v, off);
    return v;
}

__device__ __forceinline__ float sn8_silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sn8_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/// KV row layout is `cache.rs`'s: the quant array, then one f32 scale per 32-value block.
__device__ __forceinline__ float sn8_kv_value(const unsigned char* q, const float* scales, int d, int kind) {
    if (kind == SN_KV_F16) return sn8_ld_f16(q + 2 * d);
    const int b = d / SN_QBLOCK;
    const int o = d % SN_QBLOCK;
    const float sc = scales[b];
    if (kind == SN_KV_Q8_0) return (float)(int)(signed char)q[b * SN_QBLOCK + o] * sc;
    const unsigned char byte = q[b * (SN_QBLOCK / 2) + (o >> 1)];
    const int nib = (o & 1) ? (byte >> 4) : (byte & 0xF);
    return (float)(nib - 8) * sc;
}

__device__ __forceinline__ void sn8_q4k_sc_min(const unsigned char* s, int j, float* sc, float* mn) {
    unsigned int a, b;
    if (j < 4) {
        a = s[j] & 63u;
        b = s[j + 4] & 63u;
    } else {
        a = (s[j + 4] & 0xFu) | ((s[j - 4] >> 6) << 4);
        b = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
    *sc = (float)a;
    *mn = (float)b;
}

// ----------------------------------------------------------------------------------------------
// embedding rows: y[t] = embd[ids[t]] (§2), gathered, not multiplied against a one-hot vector
//
// `grid = (ceil(k / (SN_BLOCK*16)), T)`. Same per-element walk as `sn_row_gather_q4_k`; the only
// change is that the row index comes from a device-side id array, because a chunk has T of them.
// ----------------------------------------------------------------------------------------------

extern "C" __global__ void sn_row_gather_q4_k_rows(const unsigned char* __restrict__ W,
                                                   const unsigned int* __restrict__ ids,
                                                   float* __restrict__ y, int k, long ld) {
    const int t = (int)blockIdx.y;
    const long row = (long)ids[t];
    const int nb = k / SN_QK_K;
    const unsigned char* wr = W + row * (long)nb * SN_Q4K_BLOCK;
    const int lo = ((int)blockIdx.x * SN_BLOCK + (int)threadIdx.x) * 16;
    const int hi = lo + 16;
    for (int v = lo; v < hi; v++) {
        if (v >= k) break;
        const int b = v / SN_QK_K;
        const int e = v % SN_QK_K;
        const int j = e / SN_QBLOCK;
        const int hi_half = j & 1;
        const int byte = (j / 2) * SN_QBLOCK + (e % SN_QBLOCK);
        const unsigned char* blk = wr + (long)b * SN_Q4K_BLOCK;
        const float d = sn8_ld_f16(blk + 0);
        const float dmin = sn8_ld_f16(blk + 2);
        float sc, mn;
        sn8_q4k_sc_min(blk + 4, j, &sc, &mn);
        const unsigned char q = blk[16 + byte];
        const int nib = hi_half ? (q >> 4) : (q & 0xF);
        y[(long)t * ld + v] = d * sc * (float)nib - dmin * mn;
    }
}

// ----------------------------------------------------------------------------------------------
// per-head Q/K norm over a chunk (§2.3)
// ----------------------------------------------------------------------------------------------
// the `q4_ag128` embedding rows (AWQ image, §7's `sn_row_gather_q4_ag_rows`)
//
// `sn_row_gather_q4_ag` for a chunk: the row index comes from `ids[t]` because a chunk has T of
// them. Planed layout again (`dq::q4ag_split`), and the same 2144-byte row this type has.
// ----------------------------------------------------------------------------------------------

#define SN_Q4AG_K 128
#define SN_Q4AG_BYTES 67
#define SN_Q4AG_HDR 3

extern "C" __global__ void sn_row_gather_q4_ag_rows(const unsigned char* __restrict__ W,
                                                    const unsigned int* __restrict__ ids,
                                                    float* __restrict__ y, int k, long ld) {
    const int t = (int)blockIdx.y;
    const long row = (long)ids[t];
    const int nb = k / SN_Q4AG_K;
    const unsigned char* wr = W + row * (long)nb * SN_Q4AG_BYTES;
    const unsigned char* hdr = wr + (k >> 1);
    const int lo = ((int)blockIdx.x * SN_BLOCK + (int)threadIdx.x) * 16;
    const int hi = lo + 16;
    for (int v = lo; v < hi; v++) {
        if (v >= k) break;
        const int q = (wr[v >> 1] >> ((v & 1) * 4)) & 0xFu;
        const unsigned char* hb = hdr + (v / SN_Q4AG_K) * SN_Q4AG_HDR;
        const float s = sn8_ld_f16(hb);
        y[(long)t * ld + v] = ((float)q - (float)hb[2]) * s;
    }
}

// ----------------------------------------------------------------------------------------------

/// `grid = (n_qh + n_kh, T)`, one head per workgroup, `SN_BLOCK` threads. The decode kernel is the
/// same computation for T = 1; here the token offset is a stride, and the head loop is unchanged.
extern "C" __global__ void sn_qk_head_norm_rows_f32(float* __restrict__ qg, const float* __restrict__ qw,
                                                    float* __restrict__ kx, const float* __restrict__ kw,
                                                    int n_qh, int n_kh, int d, int q_stride,
                                                    long q_tok, long k_tok, float eps) {
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    float* p;
    const float* g;
    if (h < n_qh) {
        p = qg + (long)t * q_tok + (long)h * q_stride;
        g = qw;
    } else {
        p = kx + (long)t * k_tok + (long)(h - n_qh) * d;
        g = kw;
    }
    __shared__ float v[512];
    __shared__ float red[SN_BLOCK / 32];
    for (int i = (int)threadIdx.x; i < d; i += SN_BLOCK) v[i] = p[i];
    __syncthreads();
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < d; i += SN_BLOCK) ss += v[i] * v[i];
    ss = sn8_wave_sum(ss);
    if (((int)threadIdx.x & 31) == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < SN_BLOCK / 32; w++) tot += red[w];
    const float inv = rsqrtf(tot / (float)d + eps);
    for (int i = (int)threadIdx.x; i < d; i += SN_BLOCK) p[i] = v[i] * inv * g[i];
}

// ----------------------------------------------------------------------------------------------
// append T rows to one sequence's KV region
// ----------------------------------------------------------------------------------------------

__device__ __forceinline__ void sn8_append_f16_row(const float* __restrict__ src, unsigned char* __restrict__ dst,
                                                   int values) {
    for (int i = (int)threadIdx.x; i < values; i += (int)blockDim.x) sn8_st_f16(dst + 2 * i, src[i]);
}

__device__ __forceinline__ void sn8_append_q8_row(const float* __restrict__ src, unsigned char* __restrict__ qs,
                                                  float* __restrict__ scales, int values) {
    const int nb = (values + SN_QBLOCK - 1) / SN_QBLOCK;
    for (int b = (int)threadIdx.x; b < nb; b += (int)blockDim.x) {
        float amax = 0.0f;
        const int first = b * SN_QBLOCK;
        for (int j = 0; j < SN_QBLOCK && first + j < values; j++) amax = fmaxf(amax, fabsf(src[first + j]));
        const float sc = amax / 127.0f;
        scales[b] = sc;
        const float inv = sc != 0.0f ? 1.0f / sc : 0.0f;
        for (int j = 0; j < SN_QBLOCK && first + j < values; j++) {
            const int q = (int)__float2int_rn(src[first + j] * inv);
            qs[b * SN_QBLOCK + j] = (unsigned char)(char)(q < -127 ? -127 : (q > 127 ? 127 : q));
        }
    }
}

__device__ __forceinline__ void sn8_append_q4_row(const float* __restrict__ src, unsigned char* __restrict__ qs,
                                                  float* __restrict__ scales, int values) {
    const int nb = (values + SN_QBLOCK - 1) / SN_QBLOCK;
    for (int b = (int)threadIdx.x; b < nb; b += (int)blockDim.x) {
        float amax = 0.0f;
        const int first = b * SN_QBLOCK;
        for (int j = 0; j < SN_QBLOCK && first + j < values; j++) amax = fmaxf(amax, fabsf(src[first + j]));
        const float sc = amax / 7.0f;
        scales[b] = sc;
        const float inv = sc != 0.0f ? 1.0f / sc : 0.0f;
        for (int j = 0; j < SN_QBLOCK; j += 2) {
            const int v0 = first + j;
            const int v1 = first + j + 1;
            const int q0 = v0 < values ? min(15, max(0, (int)__float2int_rn(src[v0] * inv) + 8)) : 8;
            const int q1 = v1 < values ? min(15, max(0, (int)__float2int_rn(src[v1] * inv) + 8)) : 8;
            qs[b * (SN_QBLOCK / 2) + (j >> 1)] = (unsigned char)(q0 | (q1 << 4));
        }
    }
}

/// Append the T rows a chunk produced, in order. `grid = (1, T)`.
///
/// The first row is `*len - T`: the meta row the graph staged carries the length **after** the
/// whole chunk, which is also what the attention right after this reads. Keeping the index on the
/// device is what lets one captured graph serve a prefix of any length.
extern "C" __global__ void sn_kv_append_rows(const float* __restrict__ kx, const float* __restrict__ vx,
                                             unsigned char* __restrict__ kv, const int* __restrict__ len,
                                             int T, int values, long s_k, long s_v,
                                             int row_bytes, int tok_bytes, int kind) {
    const int t = (int)blockIdx.y;
    const long row = (long)(*len - T + t);
    unsigned char* kd = kv + row * (long)tok_bytes;
    unsigned char* vd = kv + row * (long)tok_bytes + row_bytes;
    const float* ksrc = kx + (long)t * s_k;
    const float* vsrc = vx + (long)t * s_v;
    if (kind == SN_KV_F16) {
        sn8_append_f16_row(ksrc, kd, values);
        sn8_append_f16_row(vsrc, vd, values);
        return;
    }
    const int qbytes = (kind == SN_KV_Q8_0) ? values : values / 2;
    if (kind == SN_KV_Q8_0) {
        sn8_append_q8_row(ksrc, kd, (float*)(kd + qbytes), values);
        sn8_append_q8_row(vsrc, vd, (float*)(vd + qbytes), values);
    } else {
        sn8_append_q4_row(ksrc, kd, (float*)(kd + qbytes), values);
        sn8_append_q4_row(vsrc, vd, (float*)(vd + qbytes), values);
    }
}

// ----------------------------------------------------------------------------------------------
// causal attention over a chunk (the prefill twin of sn_attn_decode_f32, §2.3)
//
// `grid = (n_qh, ceil(T / SN_APQ))`, block SN_ATTN_BLOCK = SN_APQ wavefronts. One wavefront owns
// one query row and keeps its `d_head/32` accumulator registers live across the whole key loop;
// the K and V tiles are loaded once per workgroup and shared by all SN_APQ queries. That reuse is
// the difference between this and running the decode kernel T times: the cached rows are read
// ceil(T/SN_APQ) times instead of T.
//
// The keys a query may see are the rows of this sequence with index <= prefix + t, i.e. everything
// appended before the chunk plus the chunk's own rows up to and including itself - which is why
// `sn_kv_append_rows` runs first and why the KV cache is the only source read here. Causality is a
// comparison against `n_prev + t`, not a separate mask buffer.
//
// The softmax is online (running max, running sum) and lives in lane 0 of each wavefront; the
// per-key probabilities are broadcast with `__shfl_sync`, so the exponentials are one per key per
// *wavefront* rather than one per key per lane (the redundant version costs more than the dots).
// ----------------------------------------------------------------------------------------------

extern "C" __global__ void sn_attn_prefill_f32(const float* __restrict__ qg,
                                               const unsigned char* __restrict__ kv,
                                               float* __restrict__ out, const int* __restrict__ len,
                                               int n_qh, int n_kvh, int d, int q_stride, int values,
                                               int row_bytes, int tok_bytes, int kind, float scale,
                                               int T, long q_tok, long o_tok) {
    const int h = (int)blockIdx.x;
    const int kh = (h * n_kvh) / n_qh;
    const int n_total = *len;
    const int n_prev = n_total - T;
    const int w = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int t = (int)blockIdx.y * SN_APQ + w;
    const bool active = t < T;
    const int tmax = (T - 1 < (int)blockIdx.y * SN_APQ + SN_APQ - 1) ? T - 1 : (int)blockIdx.y * SN_APQ + SN_APQ - 1;
    const int kmax = n_prev + tmax; // last key row any query in this workgroup may read

    const int qs_bytes = (kind == SN_KV_F16) ? values * 2 : (kind == SN_KV_Q8_0 ? values : values / 2);
    const int qs_per_head = (kind == SN_KV_F16) ? d * 2 : (kind == SN_KV_Q8_0 ? d : d / 2);

    __shared__ float tile[SN_KVT * 256];

    // This wavefront's query row, in registers for the whole key loop.
    float qq[SN_ADIM];
#pragma unroll
    for (int i = 0; i < SN_ADIM; i++) qq[i] = 0.0f;
    if (active) {
        const float* src = qg + (long)t * q_tok + (long)h * q_stride;
#pragma unroll
        for (int i = 0; i < SN_ADIM; i++) qq[i] = src[lane * SN_ADIM + i];
    }

    float acc[SN_ADIM];
#pragma unroll
    for (int i = 0; i < SN_ADIM; i++) acc[i] = 0.0f;
    float m = -INFINITY;
    float lsum = 0.0f;

    for (int kb = 0; kb <= kmax; kb += SN_KVT) {
        // The K tile is written into the same scratch the previous iteration's V accumulation is
        // still reading: without this barrier the overwrite races the read, and it shows up as a
        // handful of (query, head) pairs with a completely different output (measured: NMSE 1-5 on
        // scattered heads, which is exactly the shape a race of this kind leaves).
        __syncthreads();
        // ---- K tile -----------------------------------------------------------------------
        for (int idx = (int)threadIdx.x; idx < SN_KVT * d; idx += (int)blockDim.x) {
            const int jl = idx / d;
            const int dd = idx % d;
            const int row = kb + jl;
            if (row <= kmax && row < n_total) {
                const unsigned char* r = kv + (long)row * (long)tok_bytes;
                tile[jl * 256 + dd] = sn8_kv_value(r + kh * qs_per_head,
                                                   (const float*)(r + qs_bytes) + (kh * d) / SN_QBLOCK, dd, kind);
            } else {
                tile[jl * 256 + dd] = 0.0f;
            }
        }
        __syncthreads();

        // ---- scores, softmax and V accumulation in one pass per wavefront ------------------
        // Load the V tile into the *same* shared array only after every wavefront has read its
        // scores out of the K tile, hence the second barrier.
        float sc[SN_KVT];
#pragma unroll
        for (int jl = 0; jl < SN_KVT; jl++) sc[jl] = -INFINITY;
        if (active) {
#pragma unroll
            for (int jl = 0; jl < SN_KVT; jl++) {
                const int row = kb + jl;
                if (row > kmax || row > n_prev + t) continue; // causal
                float p = 0.0f;
#pragma unroll
                for (int i = 0; i < SN_ADIM; i++) p += qq[i] * tile[jl * 256 + lane * SN_ADIM + i];
                sc[jl] = sn8_wave_sum(p) * scale;
            }
        }
        // The running max / sum / probabilities are computed once per wavefront (lane 0) and
        // broadcast; the accumulators stay in every lane.
        float corr = 1.0f;
        if (lane == 0) {
            float nm = m;
#pragma unroll
            for (int jl = 0; jl < SN_KVT; jl++) nm = fmaxf(nm, sc[jl]);
            float add = 0.0f;
#pragma unroll
            for (int jl = 0; jl < SN_KVT; jl++) add += (sc[jl] == -INFINITY) ? 0.0f : expf(sc[jl] - nm);
            corr = (m == -INFINITY) ? 0.0f : expf(m - nm);
            lsum = lsum * corr + add;
            m = nm;
            // Publish the new probabilities for the broadcast below.
#pragma unroll
            for (int jl = 0; jl < SN_KVT; jl++) sc[jl] = (sc[jl] == -INFINITY) ? 0.0f : expf(sc[jl] - m);
        }
        // corr rescales *every* lane's accumulators, so it has to reach them: only lane 0 owns the
        // running max and sum.
        corr = __shfl_sync(0xffffffffffffffffull, corr, 0, 32);
        __syncthreads();

        // ---- V tile into the same scratch --------------------------------------------------
        for (int idx = (int)threadIdx.x; idx < SN_KVT * d; idx += (int)blockDim.x) {
            const int jl = idx / d;
            const int dd = idx % d;
            const int row = kb + jl;
            if (row <= kmax && row < n_total) {
                const unsigned char* r = kv + (long)row * (long)tok_bytes + row_bytes;
                tile[jl * 256 + dd] = sn8_kv_value(r + kh * qs_per_head,
                                                   (const float*)(r + qs_bytes) + (kh * d) / SN_QBLOCK, dd, kind);
            } else {
                tile[jl * 256 + dd] = 0.0f;
            }
        }
        __syncthreads();

        if (active) {
#pragma unroll
            for (int i = 0; i < SN_ADIM; i++) acc[i] *= corr;
#pragma unroll
            for (int jl = 0; jl < SN_KVT; jl++) {
                const float p = __shfl_sync(0xffffffffffffffffull, sc[jl], 0, 32);
                if (p == 0.0f) continue;
#pragma unroll
                for (int i = 0; i < SN_ADIM; i++) acc[i] += p * tile[jl * 256 + lane * SN_ADIM + i];
            }
        }
    }

    if (active) {
        const float ltot = __shfl_sync(0xffffffffffffffffull, lsum, 0, 32);
        const float inv = (ltot > 0.0f) ? 1.0f / ltot : 0.0f;
        float* dst = out + (long)t * o_tok + (long)h * d;
#pragma unroll
        for (int i = 0; i < SN_ADIM; i++) dst[lane * SN_ADIM + i] = acc[i] * inv;
    }
}

/// Elementwise sigmoid over the first `n` values of each token's row (§2.4's `beta`). Separate
/// from the flat `sn_sigmoid_f32` because `ssm_beta_alpha`'s output is one fused buffer holding
/// `beta | alpha` per token: a flat pass over the whole thing would soften `alpha_raw` too, which
/// is a plausible-looking wrong gate rather than a fault.
extern "C" __global__ void sn_sigmoid_rows_f32(const float* __restrict__ x, float* __restrict__ y,
                                               int n, long s_in, long s_out) {
    const long t = blockIdx.y;
    const long stride = (long)gridDim.x * (long)blockDim.x;
    for (long i = (long)blockIdx.x * (long)blockDim.x + threadIdx.x; i < (long)n; i += stride) {
        const float v = x[t * s_in + i];
        y[t * s_out + i] = 1.0f / (1.0f + expf(-v));
    }
}

// ----------------------------------------------------------------------------------------------
// GDN: the causal depthwise conv and the two norms, over a chunk (§2.4)
// ----------------------------------------------------------------------------------------------

/// `grid = (ceil(channels / SN_BLOCK), 1)`, one thread per channel, the (d_conv-1)-row window held
/// in registers across the whole chunk. The conv state is read once and rewritten once per chunk,
/// with the last d_conv-1 inputs of the chunk left in it - exactly what the per-token kernel leaves
/// after T calls, which is the property the check compares.
extern "C" __global__ void sn_gdn_conv_silu_rows_f32(const float* __restrict__ qkv, const float* __restrict__ cw,
                                                     float* __restrict__ out, float* __restrict__ state,
                                                     int channels, int d_conv, int T,
                                                     long s_qkv, long s_out, long s_state,
                                                     float* __restrict__ snap, int n_snap, long s_snap) {
    const int c = (int)blockIdx.x * SN_BLOCK + (int)threadIdx.x;
    if (c >= channels) return;
    const float* w = cw + (long)c * d_conv;
    const int rows = d_conv - 1;
    float win[8];
    for (int r = 0; r < rows && r < 8; r++) win[r] = state[(long)r * s_state + c];
    for (int t = 0; t < T; t++) {
        const float x = qkv[(long)t * s_qkv + c];
        float s = w[rows] * x;
        for (int r = 0; r < rows && r < 8; r++) s += w[r] * win[r];
        for (int r = 0; r < rows && r < 8; r++) win[r] = (r + 1 < rows) ? win[r + 1] : x;
        out[(long)t * s_out + c] = sn8_silu(s);
        // Phase 9: publish the window as it stood after **this** token. A speculative verify runs
        // T tokens through one program and keeps only a prefix of them, so the state has to be
        // recoverable at every token boundary inside the chunk, not just at the end. `snap` is this
        // execution's snapshot block and `s_snap` the stride between boundary slots, so boundary t
        // lands in slot t - the same region `cache::CacheLayout::snapshot_conv` names, which is why
        // a rollback is a copy and not a recomputation.
        if (snap && t < n_snap) {
            float* sn = snap + (long)t * s_snap;
            for (int r = 0; r < rows && r < 8; r++) sn[(long)r * s_state + c] = win[r];
        }
    }
    for (int r = 0; r < rows && r < 8; r++) state[(long)r * s_state + c] = win[r];
}

/// L2-normalise the q and k head blocks of every token in the chunk (§2.4:
/// `q / sqrt(sum(q^2) + eps)`). `grid = (2*n_k_heads, T)`, one head block per workgroup: the body
/// is `sn_gdn_l2norm_f32`'s, verbatim, with a token offset added. Deliberately not a cleverer
/// shape — this kernel is not on the prefill hot path (it reads 4 KB per token per execution), and
/// a copy of a kernel Phase 6 already proved is worth more than a wavefront-per-head variant that
/// has to be re-proved.
extern "C" __global__ void sn_gdn_l2norm_rows_f32(const float* __restrict__ in, float* __restrict__ out,
                                                  int n_kh, int dk, int T, long s_in, long s_out, float eps) {
    const int hb = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    if (hb >= 2 * n_kh || t >= T) return;
    __shared__ float v[256];
    __shared__ float red[SN_BLOCK / 32];
    const long base = (long)t * s_in + (long)hb * dk;
    for (int i = (int)threadIdx.x; i < dk; i += SN_BLOCK) v[i] = in[base + i];
    __syncthreads();
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < dk; i += SN_BLOCK) ss += v[i] * v[i];
    ss = sn8_wave_sum(ss);
    if (((int)threadIdx.x & 31) == 0) red[threadIdx.x / 32] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < SN_BLOCK / 32; w++) tot += red[w];
    const float inv = rsqrtf(tot + eps); // no /n: this is the L2 form, not an RMS norm
    const long ob = (long)t * s_out + (long)hb * dk;
    for (int i = (int)threadIdx.x; i < dk; i += SN_BLOCK) out[ob + i] = v[i] * inv;
}

// ----------------------------------------------------------------------------------------------
// the delta rule over a chunk, with the state in registers, and the head's gated norm (§2.4)
//
// `grid = (n_v_heads,)`, block = d_v * SN_GDN_LANES threads: each row of the head's state lives in
// the registers of a lane group and is read **once per chunk** instead of once per token. The
// per-token order inside the loop is unchanged from `sn_gdn_decode_norm_f32` - decay, predict,
// write, read - and the two reductions per token are a SN_GDN_LANES-wide butterfly, so the values
// are the same ones the decode path produces, in the same order. What changes is only how often the
// state is touched: 88 MB per execution per sequence (§3) paid once per chunk.
// ----------------------------------------------------------------------------------------------

extern "C" __global__ void sn_gdn_chunk_norm_f32(const float* __restrict__ conv, const float* __restrict__ ba,
                                                 const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
                                                 float* __restrict__ state, const float* __restrict__ norm_w,
                                                 const float* __restrict__ z, float* __restrict__ out,
                                                 int T, int d_v, int dk, int n_k_heads, int n_v_heads, float eps,
                                                 long s_conv, long s_ba, long s_z, long s_out,
                                                 float* __restrict__ snap, int n_snap, long s_snap) {
    const int h = (int)blockIdx.x;
    const int row = (int)threadIdx.x / SN_GDN_LANES;
    const int ln = (int)threadIdx.x % SN_GDN_LANES;
    const unsigned long long m64 = 0xffffffffffffffffull;
    const int kw = dk / SN_GDN_LANES; // values of one state row per lane
    const int kh = h % n_k_heads;

    // conv layout per token: q | k | v, `n_k_heads` blocks of dk for q and k, `n_v_heads` of d_v.
    const long qoff = (long)kh * dk + (long)ln * kw;
    const long koff = (long)n_k_heads * dk + (long)kh * dk + (long)ln * kw;
    const long voff = 2L * n_k_heads * dk + (long)h * d_v;
    float* r = state + (long)h * d_v * dk + (long)row * dk + (long)ln * kw;

    float s[64];
    if (row < d_v) {
#pragma unroll
        for (int j = 0; j < 64; j++) s[j] = (j < kw) ? r[j] : 0.0f;
    }
    // The same registers, written at a token boundary instead of at the end of the chunk: the
    // speculative verify needs the state as of every prefix it might accept (see
    // `sn_gdn_conv_silu_rows_f32` for the region convention).
    float* sn = snap ? snap + (long)h * d_v * dk + (long)row * dk + (long)ln * kw : nullptr;

    __shared__ float osh[512];
    __shared__ float red[32];
    const int nw = (int)(blockDim.x / 32);

    for (int t = 0; t < T; t++) {
        const float* ct = conv + (long)t * s_conv;
        const float beta = ba[(long)t * s_ba + h];
        const float gate = ssm_a[h] * sn8_softplus(ba[(long)t * s_ba + n_v_heads + h] + dt_bias[h]);
        const float decay = expf(gate);

        float pred = 0.0f;
        if (row < d_v) {
#pragma unroll
            for (int j = 0; j < 64; j++) {
                if (j >= kw) break;
                const float v = s[j] * decay;
                s[j] = v;
                pred += v * ct[koff + j];
            }
        }
        for (int off = 1; off < SN_GDN_LANES; off <<= 1) pred += __shfl_xor_sync(m64, pred, off, SN_GDN_LANES);
        const float delta = (row < d_v ? ct[voff + row] : 0.0f) - pred;
        float o = 0.0f;
        if (row < d_v) {
            const float d = delta * beta;
#pragma unroll
            for (int j = 0; j < 64; j++) {
                if (j >= kw) break;
                const float v = s[j] + ct[koff + j] * d;
                s[j] = v;
                o += v * ct[qoff + j];
            }
        }
        for (int off = 1; off < SN_GDN_LANES; off <<= 1) o += __shfl_xor_sync(m64, o, off, SN_GDN_LANES);
        const float core = o / sqrtf((float)dk); // §2.4: the 1/sqrt(128) factor is real

        if (sn && t < n_snap && row < d_v) {
            float* dst = sn + (long)t * s_snap;
#ifdef SN_SNAP_ONE
            // Bisect build: one value per (execution, boundary) instead of the state row. If this
            // faults, the *address* is wrong; if it does not, the fault is in the extent of the row.
            if (threadIdx.x == 0) dst[0] = s[0];
#else
#pragma unroll
            for (int j = 0; j < 64; j++) {
                if (j >= kw) break;
                dst[j] = s[j];
            }
#endif
        }
        // ---- the head's gated norm for this token, over the rows this workgroup owns --------
        __syncthreads();
        if (ln == 0 && row < d_v) osh[row] = core;
        __syncthreads();
        float ss = 0.0f;
        for (int i = (int)threadIdx.x; i < d_v; i += (int)blockDim.x) ss += osh[i] * osh[i];
        ss = sn8_wave_sum(ss);
        if (((int)threadIdx.x & 31) == 0) red[threadIdx.x / 32] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w2 = 0; w2 < nw; w2++) tot += red[w2];
        const float inv = rsqrtf(tot / (float)d_v + eps);
        if (ln == 0 && row < d_v) {
            out[(long)t * s_out + (long)h * d_v + row] =
                osh[row] * inv * norm_w[row] * sn8_silu(z[(long)t * s_z + (long)h * d_v + row]);
        }
    }

    // One write of the state, at the end of the chunk.
    if (row < d_v) {
#pragma unroll
        for (int j = 0; j < 64; j++) {
            if (j >= kw) break;
            r[j] = s[j];
        }
    }
}

// ----------------------------------------------------------------------------------------------
// Phase 9: the two pieces a speculative step needs around the recurrence.
//
// `sn_gdn_copy_f32` moves a whole sequence's GDN regions between the live cache and one of the
// snapshot slots `cache.rs` reserves. It is one launch rather than one `hipMemcpyAsync` per region
// (42 state regions + 42 conv windows = 84 calls, which is the kind of host work §4 of the design
// plan exists to avoid) and it is the rollback half only: the snapshot half happens *inside* the
// verify program, because a chunk of T tokens has to publish a state at every boundary it might
// accept and no host-side copy can see a boundary in the middle of a kernel.
//
// `words` is one region's length; `s_stride` / `d_stride` are the distances between consecutive
// regions on each side. They are *not* the same number, and that is the whole design of this
// kernel: the live GDN area interleaves state and conv per execution (stride = state_bytes +
// conv_bytes per the reservation in `cache.rs`), while one snapshot slot holds its regions
// contiguously per kind. A copy between them needs a stride on each side; `words` means
// contiguous. Getting this backwards is not a wrong answer, it is an out-of-bounds read past the
// last snapshot region - which is exactly what it was on the first run of the Phase 9 rollback.
// ----------------------------------------------------------------------------------------------

extern "C" __global__ void sn_gdn_copy_f32(float* __restrict__ dst, const float* __restrict__ src,
                                           long words, int n_regions, long s_stride, long d_stride) {
    const long total = words * (long)n_regions;
    const long stride = (long)gridDim.x * (long)blockDim.x;
    // 4-wide: this is 88 MB of f32 per direction, so the loads are the whole point.
    const long total4 = total / 4;
    for (long i4 = (long)blockIdx.x * (long)blockDim.x + (long)threadIdx.x; i4 < total4; i4 += stride) {
        const long region = i4 / (words / 4);
        const long off4 = i4 - region * (words / 4);
        const long d = region * d_stride + off4 * 4;
        const long s = region * s_stride + off4 * 4;
        float4 v = reinterpret_cast<const float4*>(src + s)[0];
        reinterpret_cast<float4*>(dst + d)[0] = v;
    }
}

/// Argmax of **every** row of a logits matrix, each written to its own host slot.
///
/// The decode program's `sn_argmax_f32` samples one row (the last one) and is unchanged; this is the
/// verify program's version, which has to name the model's own token at every position the draft
/// chain touched, because that is what acceptance is decided against. One workgroup per row
/// (`grid.x = rows`), a fixed two-stage reduce of (value, index) pairs so the winner is deterministic
/// and the tie-break is lowest-index-wins, exactly like the scalar `driver::argmax`.
extern "C" __global__ void sn_argmax_rows_f32(const float* __restrict__ logits, int vocab, long s_row, int rows,
                                              unsigned int* __restrict__ out) {
    const int r = (int)blockIdx.x;
    if (r >= rows) return;
    const float* p = logits + (long)r * s_row;
    __shared__ float bv[SN_BLOCK / 32];
    __shared__ int bi[SN_BLOCK / 32];
    float m = -INFINITY;
    int mi = 0;
    for (int i = (int)threadIdx.x; i < vocab; i += SN_BLOCK) {
        const float v = p[i];
        if (v > m) { m = v; mi = i; }
    }
    // fold inside the wavefront (a 64-bit mask: on gfx1102 the wave is 32 wide, and a mask naming
    // inactive lanes hangs it - see `sn8_wave_sum`), lowest index winning a tie
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xffffffffffffffffull, m, off);
        const int oi = __shfl_down_sync(0xffffffffffffffffull, mi, off);
        // A tie keeps the *lower* lane's index, which is the lower vocabulary id: `shfl_down` only
        // ever brings a value from a higher lane, so "strictly greater" is the whole rule.
        if (o > m) { m = o; mi = oi; }
    }
    if (((int)threadIdx.x & 31) == 0) { bv[threadIdx.x / 32] = m; bi[threadIdx.x / 32] = mi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = bv[0];
        int bmi = bi[0];
#pragma unroll
        for (int w = 1; w < SN_BLOCK / 32; w++) {
            if (bv[w] > bm || (bv[w] == bm && bi[w] < bmi)) { bm = bv[w]; bmi = bi[w]; }
        }
        out[r] = (unsigned int)bmi;
    }
}
