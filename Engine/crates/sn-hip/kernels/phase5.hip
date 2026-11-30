// SuperNova's Phase 5 kernel image: the quantised matmul set.
//
// Design-plan §7 Phase 5 is "the bandwidth half": decode is 8.8 GB of weight traffic per token
// (§5) and nothing else in the engine can pay for that. Every kernel here is written for one
// thing - read each weight byte exactly once, accumulate in f32, no shared-memory staging of
// weights (§7: "memory-bound `gemv`, ... 128-byte loads, one pass, f32 accumulate, no smem
// staging").
//
// The types are the ones the checkpoint stores (design-plan §1.2, corrected by
// `Tools/tensor_census.py`): **Q4_K, Q6_K and f32**. There is no Q2_K in this file, so the
// plan's `gemv_q2k` does not exist; `sn_gemv_q6_k` is its counterpart here. `Docs/numerics.md`
// and `Docs/bench.md` §3 record the measurements these kernels produce.
//
// The dequantisation is a transliteration of the *reference* dequantiser in
// `crates/sn-core/src/dq.rs` (itself verified against GGML's C by `Tools/dequant_ref.py`,
// design-plan §2.9): the field offsets, the Q4_K 6-bit scale/min packing, and the Q6_K
// `ql`/`qh`/signed-`sc` split are the same ones the scalar reference walks, because the Phase 5
// gate is "NMSE <= 1e-4 vs the scalar reference" against `dq::Mat::gemv` on the checkpoint's own
// tensors, not against a re-derived approximation.
//
// Q4_K's dot uses the same algebraic rearrangement `dq::q4k_dot` uses:
//     sum_i (d*sc*q_i - dm*mn) * x_i  =  d*sc * sum(q_i*x_i) - dm*mn * sum(x_i)
// which halves the multiplies per weight. It is a different *summation order* from an
// elementwise dequant-then-multiply, which is why the gate is 1e-4 and not 1e-12: the measured
// gap between the two orders is ~1e-13 (Docs/bench.md §3.2), i.e. f32 rounding only.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Workgroup size every GEMV/GEMM here is registered with (8 wavefronts of 32 on gfx1102).
// `ops::GEMV_BLOCK` in Rust must equal this; the row-group indexing below uses the *compiled*
// workgroup size for its shared-memory stride exactly as `SN_ROUTE_THREADS` does in phase4.hip,
// and `Tools/build-kernels.sh` records it in `target/phase5.meta` for the loader to refuse.
#define SN_GEMV_BLOCK 256

// Q4_K / Q6_K super-block geometry, from `dq.rs` (and `ggml-common.h`):
//   block_q4_K = { d:f16 @0, dmin:f16 @2, scales:u8[12] @4, qs:u8[128] @16 } = 144 B / 256 values
//   block_q6_K = { ql:u8[128] @0, qh:u8[64] @128, sc:i8[16] @192, d:f16 @208 } = 210 B / 256 values
#define SN_QK_K 256
#define SN_Q4K_BLOCK 144
// The wire size of a Q6_K super-block, kept for documentation. Nothing addresses with it: every
// Q6_K tensor this engine reads on the device has been repacked to a 224-byte super-block stride
// (`SN_Q6K_STRIDE`) by the uploader, see the note above `sn_gemv_q6_k`.
#define SN_Q6K_BLOCK 210
// The **device** stride of a Q6_K super-block: 224 = 16 * 14, so with a 16-byte-aligned slab every
// super-block is 16-byte aligned and its fields sit at their wire offsets (`ql` 0, `qh` 128, `sc`
// 192, `d` 208). The wire stride is 210 and 210 % 16 == 2, which makes *no* vector load inside a
// row aligned - unaligned vector loads on GCN are undefined, not checked. This is a staging
// decision, and `Substrate::upload_weights` / `gemm::upload_shapes` are the two places that make
// the device layout real; `sn-core::dq::q6k_pad` is the one place that knows how.
#define SN_Q6K_STRIDE 224

// ---------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------

struct SnF4 {
    float x, y, z, w;
};

struct SnU4 {
    unsigned int x, y, z, w;
    __device__ unsigned int& operator[](int i) { return (&x)[i]; }
    __device__ const unsigned int& operator[](int i) const { return (&x)[i]; }
};

__device__ __forceinline__ float sn_ld_f16(unsigned short h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }

__device__ __forceinline__ float sn_ld_f16(const unsigned char* p) {
    // The f16 fields are 2-byte aligned inside a 144- or 210-byte super-block whose base is even,
    // which is what every row start in this model is (ne0 is always a multiple of 256).
    return __half2float(*reinterpret_cast<const __half*>(p));
}

/// One value inside a wavefront: `part` must have room for `blockDim.x / 32` floats.
__device__ __forceinline__ float sn_wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffffffffffull, v, off);
    }
    return v;
}

/// Fold the first `n` lanes of a wavefront (n <= 32). Every lane named by the mask has to be
/// active and converged for `__shfl_down_sync` - naming 32 lanes while only `warps_per_row` of
/// them are executing is undefined and **hangs on gfx1102** (it cost a debugging session in
/// `Docs/bench.md` §3). So all 32 lanes take part and the ones past `n` contribute an exact
/// zero: the summation order stays a property of the kernel, and the value is bit-exact.
__device__ __forceinline__ float sn_wave_sum_partial(float v, int n) {
    (void)n;
    return sn_wave_sum(v);
}

/// Reduce the per-thread partials of one row's dot product. `red` is shared memory with
/// `SN_GEMV_BLOCK` floats; row groups are contiguous blocks of `warps_per_row` wavefronts, so
/// only those wavefronts' partials are summed - in a fixed order, which is why a replay is
/// bit-identical (no atomics anywhere in this file).
__device__ __forceinline__ float sn_row_group_sum(float acc, float* red, int warps_per_row) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int group = warp / warps_per_row;
    const int in_group = warp % warps_per_row;
    // Two stages, both in a fixed order: first the 32 lanes of this wavefront (each lane owns a
    // different slice of the row, so this is where the bulk of the sum is folded), then the
    // wavefronts of this row group through shared memory.
    acc = sn_wave_sum(acc);
    if (lane == 0) red[group * warps_per_row + in_group] = acc;
    __syncthreads();
    // One wavefront per row group finishes the sum (warps_per_row <= 32 by construction). All 32
    // lanes execute the shuffle butterfly; lanes past `warps_per_row` read zero, which is exact, so
    // the result is the same value whatever the split.
    if (in_group == 0) {
        float s = lane < warps_per_row ? red[group * warps_per_row + lane] : 0.0f;
        return sn_wave_sum(s);
    }
    return 0.0f;
}

/// The pre-norm the decode program folds into a GEMV (design-plan §6 P2, `norm -> gemv`):
/// `x_i` is read as `x_i * rsqrtf(mean(x^2) + eps) [* norm_w_i]`. `norm_w == nullptr` means the
/// norm is a separate launch (`sn_rmsnorm_f32`) and the GEMV reads `x` as it is.
/// Computed once per workgroup, cooperatively: every row group reads the same `x`, so this is one
/// pass over an activation vector that stays in L1/L2, not one per row.
__device__ __forceinline__ float sn_norm_scale(const float* x, int k, float eps) {
    __shared__ float part[SN_GEMV_BLOCK / 32];
    __shared__ float scale;
    float ss = 0.0f;
    for (int i = (int)threadIdx.x; i < k; i += SN_GEMV_BLOCK) {
        ss += x[i] * x[i];
    }
    ss = sn_wave_sum(ss);
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < SN_GEMV_BLOCK / 32; w++) tot += part[w];
    if (threadIdx.x == 0) scale = rsqrtf(tot / (float)k + eps);
    __syncthreads();
    return scale;
}

/// Read `x` for the dot, applying the folded norm. The values are f32 either way; a folded norm
/// costs one multiply per activation read, and activations are L1-resident, so this is not the
/// path that decides GEMV throughput - weight bytes are.
__device__ __forceinline__ float sn_xv(const float* x, int i, float scale, const float* norm_w) {
    float v = x[i] * scale;
    return norm_w ? v * norm_w[i] : v;
}

// Q4_K's scale/min packing, exactly `q4k_scale_min` in `dq.rs` (6-bit scales for sub-blocks 0..3,
// 6-bit for the mins, and the high 2 bits of each folded into the next 4 bytes).
__device__ __forceinline__ void sn_q4k_sc_min(const unsigned char* s, int j, float* ds, float* dm, float d, float dmin) {
    unsigned int sc, mn;
    if (j < 4) {
        sc = s[j] & 63u;
        mn = s[j + 4] & 63u;
    } else {
        sc = (s[j + 4] & 0xFu) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
    *ds = d * (float)sc;
    *dm = dmin * (float)mn;
}

// ---------------------------------------------------------------------------------------------
// gemv: y = W x, one output row per (32 * warps_per_row) threads
//
// `grid.x` covers ceil(n / rows_per_wg) row groups; `blockDim.x == SN_GEMV_BLOCK`. A row is
// walked by `warps_per_row` wavefronts, each taking every `warps_per_row`-th super-block, so the
// same kernel serves both shapes in this model:
//
//   * wide output (ffn_down 4096 rows, output 248320 rows): warps_per_row = 1, thousands of
//     independent row streams, and the whole point is saturating DRAM;
//   * narrow output (ssm_beta_alpha 64 rows, attn_k 1024 rows): rows are too few to fill 40 CUs,
//     so the K axis is split across wavefronts of one row group to buy parallelism. That is done
//     inside a workgroup and reduced in shared memory - **not** with atomics, so a replay is
//     bit-identical (the Phase 3 determinism property is not traded away for a few microseconds).
//
// `warps_per_row` is chosen by `gemm::pick` in Rust from (n, k) and baked into the launch.
// ---------------------------------------------------------------------------------------------

/// Q4_K, wide-load form. A wavefront loads **four super-blocks of one row per iteration**: lane
/// `l` takes the `uint4` at `qs + 32p + 16h` where `p = (l>>1)&3` is the sub-block *pair* and
/// `h = l&1` which half of its 32 bytes (`lane & 7` is the `uint4` index inside the 128 B `qs`) - one `qs[0..128)` of
/// super-blocks b, b+1, b+2, b+3 (a row's super-blocks are 144 B apart and 144 % 16 == 0, so
/// every one of these loads is 16-byte aligned).
///
/// That is 32 of the row's values per lane per load, against 8 in the first version (a `uint` per
/// lane, 128 B per wavefront). The first version measured 87-91 GB/s on this card - 31 % of the
/// measured read bandwidth - and the per-element rate it got was the same as Q6_K's despite Q4_K
/// carrying 1.46x more values per byte, which says the limit was load instructions and latency,
/// not DRAM (`Docs/bench.md` §3.2). A lane's f16 `d`/`dmin` pair also comes in one 4-byte load
/// (`d` is at 0, `dmin` at 2), and the two sub-blocks of a pair share the loaded bytes, so a pair
/// costs 1 vector load + 3 scalar header loads instead of 6+ scalar loads per 8 values.
///
/// Determinism is unchanged: the accumulation order inside a lane is fixed, and the cross-lane
/// reduce is the fixed two-stage butterfly in `sn_row_group_sum` (no atomics).
/// One Q4_K row's dot product, fully reduced. Split out of `sn_gemv_q4_k` so that
/// `sn_gemv_q4_k_pair` (Phase 7's `gemv ffn_gate + ffn_up` batch: two matrices that share one
/// input, one launch instead of two) is a row-index mapping and nothing else - the dequantise/dot
/// code exists once, and the 47 existing checks therefore cover both entry points.
/// `wr` is the base of the row, `in_row` the caller's index inside its row group, `red` the
/// workgroup's reduce scratch. Every thread of a row group must call it: the norm scale and the
/// row reduce both use `__syncthreads`.
/// Q4_K's row dot for **T token rows of activations at once**. The weight loads, the scale/min
/// decode and the super-block walk exist once; only the activation loads and the multiply-adds are
/// per token. That is the primitive Phase 9's verify step needs: two or three tokens sharing one
/// pass over the 8.8 GB of weights is the difference between a speculative step costing T tokens'
/// bandwidth and costing one (`Docs/design-plan.md` §5: past 25 t/s the only lever is *fewer weight
/// reads per emitted token*).
///
/// `acc[0..T]` comes back **unreduced** (a per-lane partial): the caller reduces T times, because
/// `sn_row_group_sum` uses the workgroup's shared scratch. Bit-identity per token is deliberate:
/// the token loop is *inside* the super-block loop and `s0/s1/a0/a1` are reset per (block, token)
/// exactly as in the T = 1 body, so `acc[t]` is the same sum in the same order as the single-row
/// kernel's - which is what lets a speculative verify leave the non-speculative tokens unchanged.
template <int T>
__device__ __forceinline__ void sn_q4k_row_dot_n(const unsigned char* __restrict__ wr, const float* __restrict__ x,
                                                 long xs, int k, const float* __restrict__ norm_w, float eps,
                                                 int warps_per_row, int in_row, float* red, float* acc) {
    const int lane = in_row & 31;
    const int wpr_idx = in_row >> 5;

    float scale[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        scale[t] = norm_w ? sn_norm_scale(x + (long)t * xs, k, eps) : 1.0f;
    }

    const int nb = k / SN_QK_K;

    const int p = (lane >> 1) & 3;   // sub-block pair inside this super-block
    const int h = lane & 1;          // which 16 bytes of the pair's 32
    const int sb = lane >> 3;        // which of the four super-blocks this wavefront covers

    // `warps_per_row` wavefronts split the super-blocks of one row; each takes every
    // `warps_per_row`-th group of four.
    for (int b0 = wpr_idx * 4; b0 < nb; b0 += warps_per_row * 4) {
        const int b = b0 + sb;
        if (b >= nb) continue;
        const unsigned char* blk = wr + (size_t)b * SN_Q4K_BLOCK;
        // d @0 and dmin @2 in one load; the pair's two scale entries in two more.
        const unsigned int dm2 = reinterpret_cast<const unsigned int*>(blk)[0];
        const float d = sn_ld_f16((unsigned short)(dm2 & 0xFFFFu));
        const float dmin = sn_ld_f16((unsigned short)(dm2 >> 16));
        const unsigned char* s = blk + 4;
        const SnU4 q = reinterpret_cast<const SnU4*>(blk + 16)[lane & 7];
        float ds0, dm0, ds1, dm1;
        sn_q4k_sc_min(s, 2 * p, &ds0, &dm0, d, dmin);
        sn_q4k_sc_min(s, 2 * p + 1, &ds1, &dm1, d, dmin);

        // Sub-block 2p is the low nibbles of the pair's bytes and 2p+1 the high nibbles *of the
        // same bytes*, but they are different elements of the row: sub-block j covers row elements
        // 32j..32j+31, so the x range differs by 32 even though the weight bytes do not.
        const int e0 = b * SN_QK_K + 64 * p + 16 * h;
        const int e1 = e0 + SN_QK_K / 8;
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float* xt = x + (long)t * xs;
            const float sc = scale[t];
            float s0 = 0.0f, s1 = 0.0f, a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned int qw = q[i];
                // Both activation vectors come in `float4`s. `x` and `norm_w` are 16-byte aligned (the
                // arena hands out 256-byte-aligned slots, and a token stride is a whole feature width,
                // a multiple of four) and `e0`/`e1` are multiples of four, so the casts are legal;
                // adding the four elements in register order keeps the sum fixed.
                const SnF4 xa = reinterpret_cast<const SnF4*>(xt + e0)[i];
                const SnF4 xb = reinterpret_cast<const SnF4*>(xt + e1)[i];
                float wa[4], wb[4];
                if (norm_w) {
                    const SnF4 na = reinterpret_cast<const SnF4*>(norm_w + e0)[i];
                    const SnF4 nb = reinterpret_cast<const SnF4*>(norm_w + e1)[i];
                    // x * rsqrt(mean(x^2)+eps) * norm_w, the same value `sn_xv` computes elementwise.
                    wa[0] = xa.x * sc * na.x; wa[1] = xa.y * sc * na.y;
                    wa[2] = xa.z * sc * na.z; wa[3] = xa.w * sc * na.w;
                    wb[0] = xb.x * sc * nb.x; wb[1] = xb.y * sc * nb.y;
                    wb[2] = xb.z * sc * nb.z; wb[3] = xb.w * sc * nb.w;
                } else {
                    wa[0] = xa.x * sc; wa[1] = xa.y * sc; wa[2] = xa.z * sc; wa[3] = xa.w * sc;
                    wb[0] = xb.x * sc; wb[1] = xb.y * sc; wb[2] = xb.z * sc; wb[3] = xb.w * sc;
                }
                s0 += wa[0] + wa[1] + wa[2] + wa[3];
                s1 += wb[0] + wb[1] + wb[2] + wb[3];
                a0 += (float)((qw >> 0) & 0xFu) * wa[0] + (float)((qw >> 8) & 0xFu) * wa[1] +
                      (float)((qw >> 16) & 0xFu) * wa[2] + (float)((qw >> 24) & 0xFu) * wa[3];
                a1 += (float)((qw >> 4) & 0xFu) * wb[0] + (float)((qw >> 12) & 0xFu) * wb[1] +
                      (float)((qw >> 20) & 0xFu) * wb[2] + (float)((qw >> 28) & 0xFu) * wb[3];
            }
            acc[t] += ds0 * a0 - dm0 * s0;
            acc[t] += ds1 * a1 - dm1 * s1;
        }
    }
}

/// The single-row form every Phase 5 check is written against: the T = 1 instantiation of the
/// template above plus the reduce, so the dequantise/dot code still exists once.
__device__ __forceinline__ float sn_q4k_row_dot(const unsigned char* __restrict__ wr, const float* __restrict__ x,
                                                int k, const float* __restrict__ norm_w, float eps, int warps_per_row,
                                                int in_row, float* red) {
    float acc = 0.0f;
    sn_q4k_row_dot_n<1>(wr, x, 0, k, norm_w, eps, warps_per_row, in_row, red, &acc);
    return sn_row_group_sum(acc, red, warps_per_row);
}

extern "C" __global__ void sn_gemv_q4_k(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                        float* __restrict__ y, int k, int n, const float* __restrict__ norm_w,
                                        float eps, int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const float v = sn_q4k_row_dot(
        W + (size_t)row * (size_t)((k / SN_QK_K) * SN_Q4K_BLOCK), x, k, norm_w, eps, warps_per_row, in_row, red);
    if ((in_row >> 5) == 0 && ((threadIdx.x & 31) == 0)) y[row] = v;
}

/// Two Q4_K matrices with the same `(k, n)` and the same input, in **one** launch: global row
/// `gr` is row `gr` of `W1` for `gr < n` and row `gr - n` of `W2` above that. That is the
/// `gemv_multi_gate_up` fusion the §6 P2 list names - `ffn_gate` and `ffn_up` are read from the
/// same normalised vector by every one of the 48 FFNs, so it removes 33 launches per token and
/// doubles the row stream each launch drives (12288 rows to 24576, which is where the small
/// tail-wave win comes from). Both matrices are Q4_K for every block in this checkpoint
/// (`Tools/tensor_census.py`), which is what makes one entry point enough; the `q+k+v` pair is
/// not, because `attn_v` is Q6_K in five blocks, so that one stays a pending name.
extern "C" __global__ void sn_gemv_q4_k_pair(const unsigned char* __restrict__ W1, const unsigned char* __restrict__ W2,
                                             const float* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
                                             int k, int n, const float* __restrict__ norm_w, float eps,
                                             int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int gr = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (gr >= 2 * n) return;
    const bool first = gr < n;
    const int row = first ? gr : gr - n;
    const unsigned char* W = first ? W1 : W2;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const float v = sn_q4k_row_dot(
        W + (size_t)row * (size_t)((k / SN_QK_K) * SN_Q4K_BLOCK), x, k, norm_w, eps, warps_per_row, in_row, red);
    if ((in_row >> 5) == 0 && ((threadIdx.x & 31) == 0)) {
        if (first) { y1[row] = v; } else { y2[row] = v; }
    }
}

/// Q6_K, wide-load form (Phase 7). The Phase 5 version walked the format the way `dq.rs` does -
/// one byte per value - and measured 102-108 GB/s, 36 % of the device's read bandwidth, against
/// Q4_K's 222-239 (`Docs/bench.md` §3.2). The reason was not the arithmetic: at 210 bytes per
/// super-block no load in a row is vector-aligned, so it *could not* issue the loads Q4_K issues.
/// With the super-block stride repacked to 224 bytes (`SN_Q6K_STRIDE`) the same shape of kernel as
/// `sn_gemv_q4_k` becomes legal, and that is what this is: a wavefront covers **four super-blocks
/// per iteration**, lane `l` takes the `uint4` `m = l & 7` of that super-block's `ql` (8 x 16 B =
/// the whole 128-byte `ql`), and one `uint4` = 16 bytes = 32 values, because byte `c` of a
/// half-block holds the low nibble of element `c` and the high nibble of element `c + 64`.
///
/// The per-lane index arithmetic below is that layout, derived from `dq::q6k_dequant` and asserted
/// against it by `sn gpu gemm` (the same oracle, the same bytes, only re-spaced by `dq::q6k_pad`):
///   half (128 values)  hb = m >> 2, and the `uint4` covers bytes 16*(m&3) .. +15 of that half
///   element indices    lo = 256b + 128hb + 16(m&3) + j,  hi = lo + 64,  j = 0..15
///   one top-bits BYTE per element  qh[128 + 32hb + l] with l = element % 32, so a 16-element run
///                      reads 16 consecutive `qh` bytes - one `uint4` - and the two bits for the
///                      low nibbles sit at shift `2g`, for the high ones at `2g + 4`, with
///                      g = (m&3)>>1 (low) and 2 + (m&3)>>1 (high). (The first version of this
///                      kernel assumed one byte per run and scored NMSE 1.9 against the oracle.)
///   two scales         sc[192 + 8hb + (m&3)] (low) and sc[192 + 8hb + 4 + (m&3)] (high) - one
///                      scale per 16 elements, which is why a 16-element run has a constant scale
/// That last fact is what makes the inner loop cheap: over a run the value is
/// `16*hi_j + nib_j - 32` with `hi_j` two bits of that element's `qh` byte, so
/// `sum(value * x) = 16*sum(hi*x) + sum(nib*x) - 32*sum(x)` - three vector sums of loaded data,
/// no per-element dequantise-and-multiply, and one `d * sc` multiply covers 16 values.
///
/// Determinism: fixed per-lane order, fixed two-stage reduce, no atomics.
/// The Q6_K row dot, split out of `sn_gemv_q6_k` the same way `sn_q4k_row_dot_n` is, for the same
/// reason: `sn_gemv_q6_k_rows` must not own a second copy of this format. Same contract: the weight
/// side is loaded once, the activation side is per token, and `acc[0..T]` comes back unreduced.
template <int T>
__device__ __forceinline__ void sn_q6k_row_dot_n(const unsigned char* __restrict__ wr, const float* __restrict__ x,
                                                 long xs, int k, const float* __restrict__ norm_w, float eps,
                                                 int warps_per_row, int in_row, float* red, float* acc) {
    const int lane = in_row & 31;
    const int wpr_idx = in_row >> 5;

    float scale[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        scale[t] = norm_w ? sn_norm_scale(x + (long)t * xs, k, eps) : 1.0f;
    }

    const int nb = k / SN_QK_K;

    const int sb = lane >> 3;              // which of the four super-blocks this wavefront covers
    const int m = lane & 7;               // which uint4 of ql (8 * 16 B = 128 B)
    // Loop-invariant per lane.
    const int hb = m >> 2;                // the 128-value half this uint4 belongs to
    const int qh_off = 128 + 32 * hb + 16 * (m & 1); // 16 qh bytes, one per element of the run
    const int sc_idx = 192 + 8 * hb + (m & 3);
    const int sh = 2 * ((m & 3) >> 1);    // low-nibble bit shift; +4 for the high nibbles
    const int e_off = 128 * hb + 16 * (m & 3);

    for (int b0 = wpr_idx * 4; b0 < nb; b0 += warps_per_row * 4) {
        const int b = b0 + sb;
        if (b >= nb) continue;
        const unsigned char* blk = wr + (size_t)b * SN_Q6K_STRIDE;
        const float d = sn_ld_f16(blk + 208);
        const SnU4 q = reinterpret_cast<const SnU4*>(blk)[m];
        const SnU4 qh = reinterpret_cast<const SnU4*>(blk + qh_off)[0];
        const float sc_lo = (float)((signed char)blk[sc_idx]);
        const float sc_hi = (float)((signed char)blk[sc_idx + 4]);

        const int e0 = b * SN_QK_K + e_off;      // low nibbles: 16 consecutive elements
        const int e1 = e0 + 64;                  // high nibbles: the next 16
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float* xt = x + (long)t * xs;
            const float sc = scale[t];
            float sx_lo = 0.0f, sn_lo = 0.0f, sh_lo = 0.0f;
            float sx_hi = 0.0f, sn_hi = 0.0f, sh_hi = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                // e0/e1 are multiples of 16, so these are aligned float4 loads (the arena hands out
                // 256-byte-aligned slots).
                const SnF4 xa = reinterpret_cast<const SnF4*>(xt + e0)[i];
                const SnF4 xb = reinterpret_cast<const SnF4*>(xt + e1)[i];
                float wa[4], wb[4];
                if (norm_w) {
                    const SnF4 na = reinterpret_cast<const SnF4*>(norm_w + e0)[i];
                    const SnF4 nb2 = reinterpret_cast<const SnF4*>(norm_w + e1)[i];
                    wa[0] = xa.x * sc * na.x; wa[1] = xa.y * sc * na.y;
                    wa[2] = xa.z * sc * na.z; wa[3] = xa.w * sc * na.w;
                    wb[0] = xb.x * sc * nb2.x; wb[1] = xb.y * sc * nb2.y;
                    wb[2] = xb.z * sc * nb2.z; wb[3] = xb.w * sc * nb2.w;
                } else {
                    wa[0] = xa.x * sc; wa[1] = xa.y * sc; wa[2] = xa.z * sc; wa[3] = xa.w * sc;
                    wb[0] = xb.x * sc; wb[1] = xb.y * sc; wb[2] = xb.z * sc; wb[3] = xb.w * sc;
                }
                const unsigned int qw = q[i];   // bytes 4i..4i+3, i.e. elements j = 4i..4i+3
                const unsigned int qb = qh[i];  // the same elements' top-two-bits bytes
                sx_lo += wa[0] + wa[1] + wa[2] + wa[3];
                sx_hi += wb[0] + wb[1] + wb[2] + wb[3];
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    const unsigned int sp = 8u * (unsigned)u;
                    sn_lo += (float)((qw >> sp) & 0xFu) * wa[u];
                    sh_lo += (float)((qb >> (sp + (unsigned)sh)) & 0x3u) * wa[u];
                    sn_hi += (float)((qw >> (sp + 4u)) & 0xFu) * wb[u];
                    sh_hi += (float)((qb >> (sp + 4u + (unsigned)sh)) & 0x3u) * wb[u];
                }
            }
            // value = (hi << 4) | nib, signed-biased by 32.
            acc[t] += d * sc_lo * (16.0f * sh_lo + sn_lo - 32.0f * sx_lo);
            acc[t] += d * sc_hi * (16.0f * sh_hi + sn_hi - 32.0f * sx_hi);
        }
    }
}

extern "C" __global__ void sn_gemv_q6_k(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                        float* __restrict__ y, int k, int n, const float* __restrict__ norm_w,
                                        float eps, int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;

    const int in_row = (int)threadIdx.x % threads_per_row;
    float acc[1] = {0.0f};
    sn_q6k_row_dot_n<1>(W + (size_t)row * (size_t)((k / SN_QK_K) * SN_Q6K_STRIDE), x, 0, k, norm_w, eps,
                        warps_per_row, in_row, red, acc);
    acc[0] = sn_row_group_sum(acc[0], red, warps_per_row);
    if (((in_row >> 5) == 0) && ((threadIdx.x & 31) == 0)) y[row] = acc[0];
}

/// The f32 row dot, same split as the two quantised ones (`sn_norm_scale` stays outside the loop,
/// the scale multiplies the finished sum once, and `acc[0..T]` comes back unreduced).
template <int T>
__device__ __forceinline__ void sn_f32_row_dot_n(const float* __restrict__ W, const float* __restrict__ x,
                                                 long xs, int k, const float* __restrict__ norm_w, float eps,
                                                 int warps_per_row, int in_row, float* acc) {
    const int threads_per_row = 32 * warps_per_row;
    const int lane = in_row & 31;
    const int wpr_idx = in_row >> 5;

    float scale[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        scale[t] = norm_w ? sn_norm_scale(x + (long)t * xs, k, eps) : 1.0f;
    }

    const int kq = k / 4;
    // `xs` is a whole feature width, so if row 0 is 16-byte aligned every row is.
    if (((k & 3) == 0) && (((uintptr_t)W + (size_t)0u) & 15u) == 0 && (((uintptr_t)x) & 15u) == 0 && (xs & 3) == 0) {
        const float4* wr = reinterpret_cast<const float4*>(W);
        const float4* w4 = norm_w ? reinterpret_cast<const float4*>(norm_w) : nullptr;
        for (int i = wpr_idx * 32 + lane; i < kq; i += threads_per_row) {
            const float4 w = wr[i];
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float4* x4 = reinterpret_cast<const float4*>(x + (long)t * xs);
                const float4 v = x4[i];
                float a = 0.0f;
                if (w4) {
                    const float4 nw = w4[i];
                    a = w.x * v.x * nw.x + w.y * v.y * nw.y + w.z * v.z * nw.z + w.w * v.w * nw.w;
                } else {
                    a = w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
                }
                acc[t] += a;
            }
        }
    } else {
        // A shape this engine does not have (every weight here is 256-aligned in k, and every
        // arena offset is 256-byte aligned), kept so the kernel is correct rather than fast-but-
        // sometimes-wrong: `gemm::pick` refuses to launch it, and `check::gemm_checks` never hits it.
        const float* wr = W;
        for (int i = wpr_idx * 32 + lane; i < k; i += threads_per_row) {
#pragma unroll
            for (int t = 0; t < T; t++) {
                const float* xt = x + (long)t * xs;
                acc[t] += wr[i] * (norm_w ? xt[i] * norm_w[i] : xt[i]);
            }
        }
    }
    // `scale` is a common factor of every term, so it goes on the sum once.
#pragma unroll
    for (int t = 0; t < T; t++) {
        acc[t] *= scale[t];
    }
}

extern "C" __global__ void sn_gemv_f32(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                       int k, int n, const float* __restrict__ norm_w, float eps,
                                       int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;

    const int in_row = (int)threadIdx.x % threads_per_row;
    float acc[1] = {0.0f};
    sn_f32_row_dot_n<1>(W + (size_t)row * (size_t)k, x, 0, k, norm_w, eps, warps_per_row, in_row, acc);
    acc[0] = sn_row_group_sum(acc[0], red, warps_per_row);
    if (((in_row >> 5) == 0) && ((threadIdx.x & 31) == 0)) y[row] = acc[0];
}

// ---------------------------------------------------------------------------------------------
// gemv over **several token rows at once**: Phase 9's speculative verify.
//
// A decode step reads 8.8 GB of weights for one token; verifying `T` candidate tokens with `T`
// separate steps reads it `T` times and buys nothing. The kernels below keep the streaming shape
// that made the Phase 7 GEMV reach 200-230 GB/s (one wavefront per row group, weights streamed, no
// shared-memory tiling, a fixed reduce) and add `T` activation streams to it, which is why they sit
// next to the row dots rather than next to the tiled GEMM: for `T` of 2-4 the tiled kernel is the
// wrong tool (its tiles are 64 tokens wide, and its weight-side fill is one value per index -
// `Docs/bench.md` §3.4), while the GEMV's cost per weight byte is unchanged.
//
// `xstride`/`ystride` are in **floats**, token-major, exactly the convention the chunk program and
// `sn_gemm_*` already use. `T` is the number of token rows one weight pass serves: a speculative verify asks for
// `n_draft + 1` of them. `SN_ROWS_MAX` is the ceiling and `prefill::MAX_ROW_GEMV_ROWS` mirrors it in
// Rust, so a program that would exceed it is refused at compile time instead of launched: a skipped
// launch leaves the *previous* numbers in the output buffer, which is the worst kind of wrong (a
// `--draft 4` run reported 0 % acceptance and a plausible top-1 before that guard existed).
// ---------------------------------------------------------------------------------------------

#define SN_ROWS_MAX 8

// One row count, end to end. The accumulators are sized `N`, not `SN_ROWS_MAX`: sized to the
// ceiling, a two-row verify keeps eight accumulators live and measures 44 % slower at the ffn_down
// shape than the same kernel sized to four, which is exactly the amortisation this kernel exists to
// provide. `red`/`ystride`/`row`/`in_row` are the caller's; the store is the group sum the
// single-row GEMV does, unchanged.
//
// The accumulators are **zeroed**, not merely declared, and that is not a style point:
// `sn_q4k_row_dot_n` accumulates with `acc[t] +=`, so an uninitialized `float acc[N]` starts the sum
// from register garbage. The T >= 2 checks passed for weeks on registers that happened to hold zero;
// the T = 1 instantiation - the one the MTP draft program runs - started some rows at 1e36 and the
// draft head came out NaN. The single-row entry point has always written `float acc = 0.0f;`.
#define SN_ROWS_CASE(N, DOT_CALL)                                                     \
    case N: {                                                                         \
        float acc[N] = { 0.0f };                                                      \
        DOT_CALL;                                                                     \
        for (int t_ = 0; t_ < N; t_++) {                                              \
            const float v_ = sn_row_group_sum(acc[t_], red, warps_per_row);            \
            if (((in_row >> 5) == 0) && ((threadIdx.x & 31) == 0))                     \
                y[(size_t)t_ * (size_t)ystride + (size_t)row] = v_;                    \
        }                                                                             \
    } break;


extern "C" __global__ void sn_gemv_q4_k_rows(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                             float* __restrict__ y, int k, int n, int T, long xstride, long ystride,
                                             int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    if (T < 1 || T > SN_ROWS_MAX) return;
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const unsigned char* wr = W + (size_t)row * (size_t)((k / SN_QK_K) * SN_Q4K_BLOCK);
    // One instantiation per token count, so the per-token accumulator arrays stay register-sized
    // and the arithmetic order per token is the single-row one (bit-identical, which is the gate).
    switch (T) {
        SN_ROWS_CASE(1, sn_q4k_row_dot_n<1>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(2, sn_q4k_row_dot_n<2>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(3, sn_q4k_row_dot_n<3>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(4, sn_q4k_row_dot_n<4>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(5, sn_q4k_row_dot_n<5>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(6, sn_q4k_row_dot_n<6>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(7, sn_q4k_row_dot_n<7>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(8, sn_q4k_row_dot_n<8>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
    }
}

extern "C" __global__ void sn_gemv_q6_k_rows(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                             float* __restrict__ y, int k, int n, int T, long xstride, long ystride,
                                             int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    if (T < 1 || T > SN_ROWS_MAX) return;
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const unsigned char* wr = W + (size_t)row * (size_t)((k / SN_QK_K) * SN_Q6K_STRIDE);
    switch (T) {
        SN_ROWS_CASE(1, sn_q6k_row_dot_n<1>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(2, sn_q6k_row_dot_n<2>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(3, sn_q6k_row_dot_n<3>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(4, sn_q6k_row_dot_n<4>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(5, sn_q6k_row_dot_n<5>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(6, sn_q6k_row_dot_n<6>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(7, sn_q6k_row_dot_n<7>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(8, sn_q6k_row_dot_n<8>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
    }
}

extern "C" __global__ void sn_gemv_f32_rows(const float* __restrict__ W, const float* __restrict__ x,
                                            float* __restrict__ y, int k, int n, int T, long xstride, long ystride,
                                            int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    if (T < 1 || T > SN_ROWS_MAX) return;
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const float* wr = W + (size_t)row * (size_t)k;
    switch (T) {
        SN_ROWS_CASE(1, sn_f32_row_dot_n<1>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
        SN_ROWS_CASE(2, sn_f32_row_dot_n<2>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
        SN_ROWS_CASE(3, sn_f32_row_dot_n<3>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
        SN_ROWS_CASE(4, sn_f32_row_dot_n<4>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
        SN_ROWS_CASE(5, sn_f32_row_dot_n<5>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
        SN_ROWS_CASE(6, sn_f32_row_dot_n<6>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
        SN_ROWS_CASE(7, sn_f32_row_dot_n<7>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
        SN_ROWS_CASE(8, sn_f32_row_dot_n<8>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, acc));
    }
}

// ---------------------------------------------------------------------------------------------
// gemm: y[t*n + row] = sum_k W[row][k] * x[t*k + k], for T > 1 (the prefill path)
//
// The decode path above never touches this: at T = 1 there is nothing to reuse. For T > 1 a weight
// element is worth T multiply-adds, which is what makes a chunked prefill read the checkpoint once
// per chunk instead of once per token (§5).
//
// Structure: 64 output rows x 64 tokens per workgroup, K walked in steps of 32, the weight tile
// dequantised into shared memory and the activation tile staged there, and plain f32
// multiply-adds (16 per thread per K step). **This is deliberately not the `mma.f32.f16` path the
// plan asks for**: the RDNA3 WMMA fragment layout is measured and written up in Docs/bench.md §3.5
// (the builtin exists and runs at a measured 34.4 TFLOP/s on this card, but its operand mapping is
// not the adjacent-rows-per-lane layout this kernel would need, and nothing here guesses at it).
// The tile is written so the FMA body can be replaced by a WMMA body without touching the
// dequantiser, the staging, or the caller. `sn bench gemm` reports this kernel against a *measured*
// f32-FMA peak and against the measured WMMA peak, and Docs/bench.md §3.4 states which gate it
// meets and which it does not.
//
// `grid = (ceil(n/64), ceil(T/64))`, `blockDim.x == SN_GEMV_BLOCK`.
// ---------------------------------------------------------------------------------------------

#define SN_RT 64
#define SN_TT 64
#define SN_KT 32
// +1 float of padding per row: a 32- or 64-wide row would otherwise map every column to one bank.
// Two different pitches, because the two tiles have different widths - `xs[SN_KT][SN_TT+1]` is 65
// floats per row, and indexing it with a 33-float pitch (the first version did) silently writes
// past the end of each row and reads a neighbour's: every GEMM check failed with NMSE ~0.9.
#define SN_PADK 33
#define SN_PADT 65

/// Dequantise element `kk` of weight row `row` into f32. One value per call, because the tile fill
//  is indexed by (row, k) - the K-quant super-block arithmetic is identical to the GEMV's.
__device__ __forceinline__ float sn_w1_q4k(const unsigned char* W, int row, int k, int kk) {
    const int nb = k / SN_QK_K;
    const unsigned char* blk = W + (size_t)row * (size_t)(nb * SN_Q4K_BLOCK) + (size_t)(kk / SN_QK_K) * SN_Q4K_BLOCK;
    const int j = (kk % SN_QK_K) / 32;
    const int i = kk % 32;
    float ds, dm;
    sn_q4k_sc_min(blk + 4, j, &ds, &dm, sn_ld_f16(blk), sn_ld_f16(blk + 2));
    const unsigned int q = (blk[16 + (j / 2) * 32 + i] >> ((j & 1) * 4)) & 0xFu;
    return ds * (float)q - dm;
}

__device__ __forceinline__ float sn_w1_q6k(const unsigned char* W, int row, int k, int kk) {
    const int nb = k / SN_QK_K;
    const unsigned char* blk = W + (size_t)row * (size_t)(nb * SN_Q6K_STRIDE) + (size_t)(kk / SN_QK_K) * SN_Q6K_STRIDE;
    const int hb = (kk % SN_QK_K) / 128;
    const int l = kk % 32;
    const int g = (kk % 128) / 32;
    const unsigned int nib = (g == 0) ? (blk[64 * hb + l] & 0xFu)
                       : (g == 1)    ? (blk[64 * hb + 32 + l] & 0xFu)
                       : (g == 2)    ? (blk[64 * hb + l] >> 4)
                                     : (blk[64 * hb + 32 + l] >> 4);
    const unsigned int bits = (blk[128 + 32 * hb + l] >> (2 * g)) & 0x3u;
    const int qv = (int)(((bits << 4) | nib)) - 32;
    return sn_ld_f16(blk + 208) * (float)(*((const signed char*)(blk + 192 + 8 * hb) + l / 16 + 2 * g)) * (float)qv;
}

/// The shared tiled body. `LOAD_W(row, kk)` yields the weight value.
template <typename LoadW>
__device__ __forceinline__ void sn_gemm_body(const float* __restrict__ X, float* __restrict__ Y,
                                             int k, int n, int T, LoadW load_w) {
    __shared__ float ws[SN_RT][SN_PADK];
    __shared__ float xs[SN_KT][SN_PADT];

    const int row0 = (int)blockIdx.x * SN_RT;
    const int tok0 = (int)blockIdx.y * SN_TT;
    // 256 threads as 16 x 16, each owning 4 rows x 4 tokens.
    const int tr = ((int)threadIdx.x >> 4) * 4;
    const int tc = ((int)threadIdx.x & 15) * 4;

    float acc[4][4];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int bq = 0; bq < 4; bq++) acc[a][bq] = 0.0f;

    const int fill_row = (int)threadIdx.x >> 2;
    const int fill_k = ((int)threadIdx.x & 3) * (SN_KT / 4);

    for (int k0 = 0; k0 < k; k0 += SN_KT) {
#pragma unroll
        for (int i = 0; i < SN_KT / 4; i++) {
            const int kk = k0 + fill_k + i;
            const int r = row0 + fill_row;
            ws[fill_row][fill_k + i] = (r < n) ? load_w(r, kk) : 0.0f;
        }
        // Stage the activation tile (SN_KT x SN_TT), `X` being [token][k] in the arena layout the
        // Phase 4 kernels already use (`out[t*sout + i]`), so this reads a column of X.
#pragma unroll
        for (int i = 0; i < (SN_KT * SN_TT) / SN_GEMV_BLOCK; i++) {
            const int idx = (int)threadIdx.x + i * SN_GEMV_BLOCK;
            const int kk = idx / SN_TT;
            const int tt = idx % SN_TT;
            const int tok = tok0 + tt;
            xs[kk][tt] = (k0 + kk < k && tok < T) ? X[(size_t)tok * (size_t)k + (size_t)(k0 + kk)] : 0.0f;
        }
        __syncthreads();

        for (int kk = 0; kk < SN_KT; kk++) {
            float w[4], xv[4];
#pragma unroll
            for (int a = 0; a < 4; a++) w[a] = ws[tr + a][kk];
#pragma unroll
            for (int bq = 0; bq < 4; bq++) xv[bq] = xs[kk][tc + bq];
#pragma unroll
            for (int a = 0; a < 4; a++)
#pragma unroll
                for (int bq = 0; bq < 4; bq++) acc[a][bq] += w[a] * xv[bq];
        }
        __syncthreads();
    }

    for (int a = 0; a < 4; a++) {
        const int row = row0 + tr + a;
        if (row >= n) continue;
        for (int bq = 0; bq < 4; bq++) {
            const int tok = tok0 + tc + bq;
            if (tok < T) Y[(size_t)tok * (size_t)n + row] = acc[a][bq];
        }
    }
}

struct SnLoadQ4K {
    const unsigned char* W;
    int k;
    __device__ float operator()(int row, int kk) const { return sn_w1_q4k(W, row, k, kk); }
};
struct SnLoadQ6K {
    const unsigned char* W;
    int k;
    __device__ float operator()(int row, int kk) const { return sn_w1_q6k(W, row, k, kk); }
};
struct SnLoadF32 {
    const float* W;
    int k;
    __device__ float operator()(int row, int kk) const { return W[(size_t)row * (size_t)k + kk]; }
};

extern "C" __global__ void sn_gemm_q4_k(const unsigned char* __restrict__ W, const float* __restrict__ X,
                                        float* __restrict__ Y, int k, int n, int T) {
    sn_gemm_body(X, Y, k, n, T, SnLoadQ4K{W, k});
}

extern "C" __global__ void sn_gemm_q6_k(const unsigned char* __restrict__ W, const float* __restrict__ X,
                                        float* __restrict__ Y, int k, int n, int T) {
    sn_gemm_body(X, Y, k, n, T, SnLoadQ6K{W, k});
}

extern "C" __global__ void sn_gemm_f32(const float* __restrict__ W, const float* __restrict__ X,
                                       float* __restrict__ Y, int k, int n, int T) {
    sn_gemm_body(X, Y, k, n, T, SnLoadF32{W, k});
}

// ---------------------------------------------------------------------------------------------
// The two references the Phase 5 gates are quoted against. Both are *measured on this device*, so
// `Docs/bench.md` §3 never quotes a datasheet figure (design-plan §8: "every phase ships a
// measurement, not an adjective").
// ---------------------------------------------------------------------------------------------

/// Read-only bandwidth: sum a large buffer with float4 loads and fold the per-thread partials with
/// atomics (the value is not used for anything except keeping the loads live). This is the
/// "measured device bandwidth" the >= 80 % GEMV gate is a fraction of.
extern "C" __global__ void sn_read_bw(const float4* __restrict__ p, size_t n4, float* out) {
    float acc = 0.0f;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 1234.5f) atomicAdd(out, acc);
}

/// Pure-register f32 FMA throughput: 8 independent accumulators so the limit is issue rate, not
/// latency. This is the ceiling the tiled GEMM above is measured against.
extern "C" __global__ void sn_peak_fma_f32(float* out, int iters) {
    float a0 = 1.0f, a1 = 1.0f, a2 = 1.0f, a3 = 1.0f, a4 = 1.0f, a5 = 1.0f, a6 = 1.0f, a7 = 1.0f;
    const float s = 1.0000001f;
    for (int i = 0; i < iters; i++) {
        a0 = fmaf(a0, s, 1.0f);
        a1 = fmaf(a1, s, 2.0f);
        a2 = fmaf(a2, s, 3.0f);
        a3 = fmaf(a3, s, 4.0f);
        a4 = fmaf(a4, s, 5.0f);
        a5 = fmaf(a5, s, 6.0f);
        a6 = fmaf(a6, s, 7.0f);
        a7 = fmaf(a7, s, 8.0f);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

/// The WMMA probe: `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` exists for gfx1102 and this loop
/// is the measured peak (Docs/bench.md §3.5). A dependent accumulator chain, so it is a lower
/// bound on the machine's WMMA issue rate and an upper bound on what a kernel can hope for.
#if defined(__gfx11__)
// The builtin is gated on `wmma-256b-insts` + wavefrontsize32, i.e. RDNA3 (gfx11) only: the same
// image compiled for gfx1035 (this box reports both ISAs) rejects it, which is exactly the
// "don't build a kernel that cannot launch here" rule in design-plan §8. On a non-gfx11 target the
// probe exists but reports 0, and `sn bench gemm` prints the peak as unavailable.
typedef _Float16 __attribute__((ext_vector_type(16))) sn_h16;
typedef float __attribute__((ext_vector_type(8))) sn_f8;

extern "C" __global__ void sn_peak_wmma(float* out, int iters) {
    sn_h16 a{}, b{};
    sn_f8 c{};
    a[0] = (_Float16)1.0f;
    b[0] = (_Float16)1.0f;
    for (int i = 0; i < iters; i++) {
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) s += c[i];
        out[blockIdx.x] = s;
    }
}
#else
extern "C" __global__ void sn_peak_wmma(float* out, int iters) {
    if (threadIdx.x == 0) out[blockIdx.x] = 0.0f;
}
#endif

// ---------------------------------------------------------------------------------------------
// debug probe (not part of the engine): one 32-thread workgroup, one output row, no split. It
// writes each lane's accumulator so a wrong element->byte mapping shows up as *which* lane is
// non-zero for a one-hot activation. `sn gpu gemm` runs it only under SN_DEBUG.
// ---------------------------------------------------------------------------------------------
extern "C" __global__ void sn_dbg_q4k_lane(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                           float* __restrict__ out, int k) {
    const int lane = (int)threadIdx.x;
    const int nb = k / SN_QK_K;
    float acc = 0.0f;
    const int p = lane >> 3;
    const int iv = 4 * (lane & 7);
    for (int b = 0; b < nb; b++) {
        const unsigned char* blk = W + (size_t)b * SN_Q4K_BLOCK;
        const float d = sn_ld_f16(blk);
        const float dmin = sn_ld_f16(blk + 2);
        const unsigned char* s = blk + 4;
        const unsigned int q = reinterpret_cast<const unsigned int*>(blk + 16)[lane];
#pragma unroll
        for (int t = 0; t < 2; t++) {
            const int j = 2 * p + t;
            float ds, dm;
            sn_q4k_sc_min(s, j, &ds, &dm, d, dmin);
            const int shift = (j & 1) * 4;
            const int vbase = b * SN_QK_K + 32 * j + iv;
            float sx = 0.0f, sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float xv = x[vbase + i];
                sx += xv;
                sq += (float)((q >> (shift + 8 * i)) & 0xFu) * xv;
            }
            acc += ds * sq - dm * sx;
        }
    }
    out[lane] = acc;
}

/// Same signature as the GEMV kernels, no work: reports what the arguments actually contain. The
/// Phase 5 debugging session (design-plan Phase 5 status) turned on this, not on reading the code.
extern "C" __global__ void sn_dbg_args(float* __restrict__ out, int k, int n,
                                       const float* __restrict__ norm_w, float eps, int warps_per_row) {
    if (threadIdx.x == 0) {
        out[0] = (float)warps_per_row;
        out[1] = (float)k;
        out[2] = (float)n;
        out[3] = eps;
        out[4] = norm_w ? 1.0f : 0.0f;
        out[5] = (float)blockDim.x;
        out[6] = (float)gridDim.x;
    }
}

// ---------------------------------------------------------------------------------------------
// `q4_ag128` — the private AWQ-derived element type (`Docs/awq-plan.md` §6).
//
// THE DEVICE LAYOUT IS NOT THE FILE LAYOUT. This is the alignment decision `Docs/awq-plan.md`
// §12C/§12D says phase D has to make, so it is made here, in one paragraph, and everything below
// reads the layout it chooses.
//
// A file block is 67 B: 64 nibble bytes, then an f16 scale and a byte zero-point. Block `b` of a
// row therefore starts at 67b, which is 2-aligned at best — the Q6_K situation (210 B, 210 % 16
// == 2), where the answer was a *staging* decision: `dq::q6k_pad` gives the super-blocks a 224-byte
// device stride so the vector loads exist. The two options §12C lists for this type are byte loads
// (no staging, no extra bytes, and the Q6_K history says it measures ~45 % of the vector form) or a
// padded stride (72 B = 8-aligned costs +7.5 % of the bytes, 80 B = 16-aligned costs +19 %, which
// hands back the whole §2.1 byte win this phase exists to collect).
//
// There is a third option that costs no bytes and lands every load: **split the block into planes
// per row**. A row becomes
//
//     [ 64·nb bytes: the nibble planes of blocks 0..nb-1, concatenated, block b at 64b ]
//     [  3·nb bytes: the headers, block b at 3b = scale:f16 LE, zp:u8                     ]
//
// `row_bytes` is still 67·nb, so `dq::device_size`, the offset arithmetic in `upload_weights`, the
// plan model and `Tools/roofline.py`'s byte count are all unchanged — the repack is a permutation,
// not an expansion (the measured bytes are in §12D). Alignment works out because every `k` in this
// model is a multiple of 128: the nibble plane starts at the row start and is 64·nb = 2048/4096/
// 6144 B, and the header plane follows it, so with a 256-aligned tensor base every row start
// (67·nb = 2144/4288/6432), every nibble plane and every header plane is 16-byte aligned. A
// wavefront then reads **eight whole blocks per iteration** (32 lanes x 16 B = 512 B = 8 x 64),
// which is the same perfectly-coalesced pattern `sn_gemv_q4_k` uses, and reads 24 header bytes
// that 32 lanes touch redundantly — L1 broadcast, not DRAM traffic.
//
// `dq::q4ag_split` in `sn-core::dq` is the one place that knows how to make those bytes; the two
// uploaders (`Substrate::upload_weights`, `gemm::upload_shapes`) call it, and every kernel below —
// including the phase C scalar oracle, which now reads planes too — reads only that layout. The
// host oracle (`dq::Mat`) keeps reading the file's own bytes, which is what makes `sn gpu dq` and
// `sn gpu gemm` the check they claim to be: planes through the vector kernel vs wire bytes through
// `dq::Mat`.
// ---------------------------------------------------------------------------------------------
#define SN_Q4AG_K 128        // elements per block
#define SN_Q4AG_BYTES 67     // file bytes per block, and per row: nb * 67
#define SN_Q4AG_NIB 64       // nibble bytes per block (the first plane)
#define SN_Q4AG_HDR 3        // header bytes per block (the second plane): scale f16 LE, zp u8

/// Dequantise `nrows` rows starting at row `row0` of a k-contiguous `q4_ag128` tensor whose rows are
/// `row_bytes` apart, writing `out` in element order. Grid-stride: the caller may launch any grid.
extern "C" __global__ void sn_dq_q4_ag(const unsigned char* __restrict__ W, float* __restrict__ out,
                                       int row0, int nrows, int row_elems, int row_bytes) {
    const size_t total = (size_t)nrows * (size_t)row_elems;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += step) {
        const size_t r = e / (size_t)row_elems;          // row within this launch
        const int i = (int)(e % (size_t)row_elems);      // element within the row
        const unsigned char* wr = W + (size_t)(row0 + r) * (size_t)row_bytes;
        // One byte load from the nibble plane, three from the header plane: element 2j is the low
        // nibble of nibble byte j and 2j+1 the high one (`dq::q4ag_dequant`, `Docs/awq-plan.md`
        // §1.2/§6). Nothing here is vectorised on purpose: this is the reading a fast kernel is
        // blamed against, so it must have no arithmetic and no layout assumption of its own beyond
        // the planes above.
        const unsigned char qb = wr[(i >> 1)];
        const int q = (i & 1) ? (qb >> 4) : (qb & 0xF);
        const unsigned char* hb = wr + (size_t)(row_elems >> 1) + (size_t)(i / SN_Q4AG_K) * SN_Q4AG_HDR;
        const unsigned short sh = (unsigned short)hb[0] | ((unsigned short)hb[1] << 8);
        // Two byte loads, then the device's own f16 -> f32: `f16_to_f32` in `dq.rs` on the host.
        out[e] = ((float)q - (float)hb[2]) * sn_ld_f16(sh);
    }
}

// ---------------------------------------------------------------------------------------------
// The phase D fast path. `sn_q4ag_row_dot_n` is the one implementation of the format, in the same
// shape as `sn_q4k_row_dot_n` / `sn_q6k_row_dot_n`: the weight side is loaded once, the
// activation side is per token, and `acc[0..T]` comes back **unreduced** for the caller to reduce
// with `sn_row_group_sum` (fixed order, no atomics — the Phase 3 determinism property).
//
// The arithmetic is the factored form of the same contract `dq::q4ag_dot` uses:
//     sum_i (q_i - zp) * s * x_i  =  s * ( sum(q_i * x_i) - zp * sum(x_i) )
// one f16 read and one zp byte per **128** elements (Q4_K decodes a scale/min pair per 32), and no
// per-element dequantise-and-multiply: 8 mask/shifts and 8 multiply-adds per 4 bytes, exactly the
// cost `sn_gemv_q4_k` pays for the same 4 bytes, with a fourth the header work. That is what the
// §12D gate ("within 5 % of the Q4_K GEMV's achieved GB/s") is really testing.
//
// The folded pre-norm is the same `norm_w`/`eps` pair the other row dots take, so the Phase 7
// `norm_into_gemv` fusion works for this type without a second kernel; the common `rsqrt` factor is
// applied to the finished block sum once, exactly as `sn_f32_row_dot_n` does.
// ---------------------------------------------------------------------------------------------

template <int T>
__device__ __forceinline__ void sn_q4ag_row_dot_n(const unsigned char* __restrict__ wr, const float* __restrict__ x,
                                                  long xs, int k, const float* __restrict__ norm_w, float eps,
                                                  int warps_per_row, int in_row, float* red, float* acc) {
    const int lane = in_row & 31;
    const int wpr_idx = in_row >> 5;

    float nrm[T];
#pragma unroll
    for (int t = 0; t < T; t++) {
        nrm[t] = norm_w ? sn_norm_scale(x + (long)t * xs, k, eps) : 1.0f;
    }

    const int nb = k / SN_Q4AG_K;
    const unsigned char* hdr = wr + (size_t)(k >> 1);   // the header plane of this row
    const int sb = lane >> 2;   // which of the eight blocks this wavefront covers
    const int h = lane & 3;     // which uint4 of that block's 64 nibble bytes

    for (int b0 = wpr_idx * 8; b0 < nb; b0 += warps_per_row * 8) {
        const int b = b0 + sb;
        if (b >= nb) continue;
        const SnU4 q = reinterpret_cast<const SnU4*>(wr + (size_t)b * SN_Q4AG_NIB)[h];
        const unsigned char* hb = hdr + (size_t)b * SN_Q4AG_HDR;
        // The header plane is 3 bytes per block, so the f16 is read from two bytes rather than with
        // an aligned 2-byte load; that is two L1 byte loads per 32 values, not a per-value cost.
        const float bs = sn_ld_f16((unsigned short)hb[0] | ((unsigned short)hb[1] << 8));
        const float bz = (float)hb[2];

        // The 16 bytes this lane loaded are elements 32h..32h+63 of the block: byte j of the plane
        // holds element 2i in its low nibble and 2i+1 in its high one, so a dword's four bytes are
        // eight consecutive elements (two float4s), not two 4-element streams like Q4_K's halves.
        const int e0 = b * SN_Q4AG_K + 32 * h;
#pragma unroll
        for (int t = 0; t < T; t++) {
            const float* xt = x + (long)t * xs;
            float sx = 0.0f, sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const unsigned int qw = q[i];
                const SnF4 xa = reinterpret_cast<const SnF4*>(xt + e0 + 8 * i)[0];
                const SnF4 xb = reinterpret_cast<const SnF4*>(xt + e0 + 8 * i + 4)[0];
                float wa[4], wb[4];
                if (norm_w) {
                    const SnF4 na = reinterpret_cast<const SnF4*>(norm_w + e0 + 8 * i)[0];
                    const SnF4 nb2 = reinterpret_cast<const SnF4*>(norm_w + e0 + 8 * i + 4)[0];
                    wa[0] = xa.x * na.x; wa[1] = xa.y * na.y; wa[2] = xa.z * na.z; wa[3] = xa.w * na.w;
                    wb[0] = xb.x * nb2.x; wb[1] = xb.y * nb2.y; wb[2] = xb.z * nb2.z; wb[3] = xb.w * nb2.w;
                } else {
                    wa[0] = xa.x; wa[1] = xa.y; wa[2] = xa.z; wa[3] = xa.w;
                    wb[0] = xb.x; wb[1] = xb.y; wb[2] = xb.z; wb[3] = xb.w;
                }
                sq += (float)((qw >> 0) & 0xFu) * wa[0] + (float)((qw >> 4) & 0xFu) * wa[1] +
                      (float)((qw >> 8) & 0xFu) * wa[2] + (float)((qw >> 12) & 0xFu) * wa[3];
                sq += (float)((qw >> 16) & 0xFu) * wb[0] + (float)((qw >> 20) & 0xFu) * wb[1] +
                      (float)((qw >> 24) & 0xFu) * wb[2] + (float)((qw >> 28) & 0xFu) * wb[3];
                sx += wa[0] + wa[1] + wa[2] + wa[3] + wb[0] + wb[1] + wb[2] + wb[3];
            }
            // `value = (q - zp) * scale`, and the norm's `rsqrt` factor is common to the whole row.
            //
            // The rounding is written with the intrinsics, and that is not decoration. Both entry
            // points below instantiate *this* body, so a difference between them can only come from
            // the compiler - and one did: in the T-row kernel `norm_w` is a literal `nullptr`, so
            // `nrm[t]` folds to 1.0f, the multiply disappears, and `bs*sq - bs*bz*sx` gets contracted
            // into a different sequence of fused operations than in the single-row GEMV, where
            // `norm_w` is a run-time argument. The result was a 2e-7 relative difference between two
            // kernels that contain the same source - enough to fail the Phase 9 "a verify step is
            // bit-identical to the decode GEMV" gate (NMSE against the scalar oracle stayed at 1e-13,
            // so the values were right and only the *order* was not). Pinning each operation's
            // rounding makes the two instantiations the same sum by construction. The cost is two
            // extra roundings per 128 values, not extra instructions: FMA is still what the compiler
            // emits for the nibble products above.
            const float p1 = __fmul_rn(bs, sq);
            const float p2 = __fmul_rn(__fmul_rn(bs, bz), sx);
            // The folded pre-norm is a common factor of every term, so it goes on the block's term
            // rather than on each activation read - and on the *term*, never on `acc[t]`, which
            // carries the earlier blocks: scaling the accumulator per block would apply it once per
            // super-block (it did, and every `+ norm folded` row came out with NMSE ~1e1).
            float term = __fadd_rn(p1, -p2);
            if (nrm[t] != 1.0f) {
                term = __fmul_rn(term, nrm[t]);
            }
            acc[t] = __fadd_rn(acc[t], term);
        }
    }
}

/// The single-row form, same contract as `sn_q4k_row_dot`: the template plus the reduce.
__device__ __forceinline__ float sn_q4ag_row_dot(const unsigned char* __restrict__ wr, const float* __restrict__ x,
                                                 int k, const float* __restrict__ norm_w, float eps, int warps_per_row,
                                                 int in_row, float* red) {
    float acc = 0.0f;
    sn_q4ag_row_dot_n<1>(wr, x, 0, k, norm_w, eps, warps_per_row, in_row, red, &acc);
    return sn_row_group_sum(acc, red, warps_per_row);
}

extern "C" __global__ void sn_gemv_q4_ag(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                         float* __restrict__ y, int k, int n, const float* __restrict__ norm_w,
                                         float eps, int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const float v = sn_q4ag_row_dot(
        W + (size_t)row * (size_t)((k / SN_Q4AG_K) * SN_Q4AG_BYTES), x, k, norm_w, eps, warps_per_row, in_row, red);
    if ((in_row >> 5) == 0 && ((threadIdx.x & 31) == 0)) y[row] = v;
}

/// Two `q4_ag128` matrices with the same `(k, n)` and the same input in one launch — the
/// `ffn_gate` + `ffn_up` fusion, which is *more* relevant here than on the GGUF path because an AWQ
/// image stores every FFN at one type (`Tools/tensor_census.py` on the GGUF says `ffn_down` is
/// Q4_K/Q6_K by block; there is no such split in this one). Same row mapping as
/// `sn_gemv_q4_k_pair`, and the same single implementation of the format underneath.
extern "C" __global__ void sn_gemv_q4_ag_pair(const unsigned char* __restrict__ W1, const unsigned char* __restrict__ W2,
                                              const float* __restrict__ x, float* __restrict__ y1, float* __restrict__ y2,
                                              int k, int n, const float* __restrict__ norm_w, float eps,
                                              int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int gr = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (gr >= 2 * n) return;
    const bool first = gr < n;
    const int row = first ? gr : gr - n;
    const unsigned char* W = first ? W1 : W2;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const float v = sn_q4ag_row_dot(
        W + (size_t)row * (size_t)((k / SN_Q4AG_K) * SN_Q4AG_BYTES), x, k, norm_w, eps, warps_per_row, in_row, red);
    if ((in_row >> 5) == 0 && ((threadIdx.x & 31) == 0)) {
        if (first) { y1[row] = v; } else { y2[row] = v; }
    }
}
extern "C" __global__ void sn_gemv_q4_ag_rows(const unsigned char* __restrict__ W, const float* __restrict__ x,
                                              float* __restrict__ y, int k, int n, int T, long xstride, long ystride,
                                              int warps_per_row) {
    __shared__ float red[SN_GEMV_BLOCK];
    if (T < 1 || T > SN_ROWS_MAX) return;
    const int threads_per_row = 32 * warps_per_row;
    const int rows_per_wg = SN_GEMV_BLOCK / threads_per_row;
    const int row = (int)blockIdx.x * rows_per_wg + (int)threadIdx.x / threads_per_row;
    if (row >= n) return;
    const int in_row = (int)threadIdx.x % threads_per_row;
    const unsigned char* wr = W + (size_t)row * (size_t)((k / SN_Q4AG_K) * SN_Q4AG_BYTES);
    switch (T) {
        SN_ROWS_CASE(1, sn_q4ag_row_dot_n<1>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(2, sn_q4ag_row_dot_n<2>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(3, sn_q4ag_row_dot_n<3>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(4, sn_q4ag_row_dot_n<4>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(5, sn_q4ag_row_dot_n<5>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(6, sn_q4ag_row_dot_n<6>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(7, sn_q4ag_row_dot_n<7>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
        SN_ROWS_CASE(8, sn_q4ag_row_dot_n<8>(wr, x, xstride, k, nullptr, 0.0f, warps_per_row, in_row, red, acc));
    }
}

// ---------------------------------------------------------------------------------------------
// `q4_ag128` above
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// The tiled prefill GEMM for `q4_ag128`: the same `sn_gemm_body` the Q4_K/Q6_K/f32 paths use, with
// a one-value weight loader for the planed layout. `sn_gemm_body` dequantises the weight tile into
// shared memory, so this is the one place the type is read by element index rather than by wavefront
// stream; getting it wrong is what the `gemm ... x T=8/64/512` rows of `sn gpu gemm` catch, and the
// reason it exists at all is that `pick_path` sends T >= 8 to this kernel whatever the type.
// ---------------------------------------------------------------------------------------------

/// Dequantise element `kk` of weight row `row`. Same two planes the GEMV reads: the nibble plane at
/// the row start (`kk/2` is the byte, the parity of `kk` the nibble), the 3-byte header plane at
/// `row_elems/2 + 3*(kk/128)`.
__device__ __forceinline__ float sn_w1_q4ag(const unsigned char* W, int row, int k, int kk) {
    const int nb = k / SN_Q4AG_K;
    const unsigned char* wr = W + (size_t)row * (size_t)(nb * SN_Q4AG_BYTES);
    const int q = (wr[kk >> 1] >> ((kk & 1) * 4)) & 0xFu;
    const unsigned char* hb = wr + (size_t)(k >> 1) + (size_t)(kk / SN_Q4AG_K) * SN_Q4AG_HDR;
    return ((float)q - (float)hb[2]) * sn_ld_f16((unsigned short)hb[0] | ((unsigned short)hb[1] << 8));
}

struct SnLoadQ4Ag {
    const unsigned char* W;
    int k;
    __device__ float operator()(int row, int kk) const { return sn_w1_q4ag(W, row, k, kk); }
};

extern "C" __global__ void sn_gemm_q4_ag(const unsigned char* __restrict__ W, const float* __restrict__ X,
                                         float* __restrict__ Y, int k, int n, int T) {
    sn_gemm_body(X, Y, k, n, T, SnLoadQ4Ag{W, k});
}
