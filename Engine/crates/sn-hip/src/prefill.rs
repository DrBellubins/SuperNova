//! Phase 8: the prefill fast path — compile **a chunk of T tokens** instead of one token.
//!
//! The decode program ([`crate::decode`]) is the same walk with `t = 1`. This module exists because
//! a chunk is not "run the decode program T times": it changes exactly three things, and everything
//! else is shared with the decode path on purpose (one emission site, one trunk walk, one
//! description of the arena).
//!
//! 1. **The matmuls become GEMMs.** `pick_path` already says T >= 8 wants the tiled kernel; one
//!    weight byte is worth T multiply-adds. The activation layout the GEMM already reads and writes
//!    is token-major (`(feature i, token t)` at `t*ld + i`), which is also what the Phase 4
//!    kernels' token strides mean, so no buffer changes shape.
//! 2. **The recurrences run over the chunk.** The GDN state is read once per chunk and written once
//!    per chunk instead of once per token (88 MB per execution per sequence, §3), and the KV rows are
//!    appended as a block so the attention reads a prefix instead of re-reading the cache per token.
//! 3. **Positions arrive as an array.** A decode step reads one `pos`; a chunk reads row `t` of
//!    `slots.pos_rows`, which is the rope kernel's existing contract (`pos[t]`), one row wider.
//!
//! What is *not* different: the arithmetic. Same §2.4 order (decay -> predict -> write -> read), same
//! two `1/sqrt(128)` factors, same online softmax, same mHC stream boundaries (asked of the plan
//! through [`decode::stream_handoff`], not from `mhc.start`/`mhc.end`). That is what makes the
//! Phase 8 gate — "output still matching the naive path" — a same-mathematics comparison.
//!
//! A program is captured **per exact chunk length**, not per maximum one: every grid is sized for
//! the T it runs, so no launch computes a padding token and nothing reads a row that was never
//! written. Chunk lengths are few (the configured chunk size, plus the remainder of a prompt), and
//! the graphs are cached in the engine.

use sn_core::error::{Error, Result};
use sn_core::plan::Plan;

use crate::decode::CacheArgs;
use crate::decode::{self, Bases, Builder, Fusion, ProgramSpec, StreamHandoff};
use crate::gemm;
use crate::hip::Device;
use crate::kernels::{DType, KernelRegistry};
use crate::ops::{grid1d, BLOCK, GEMV_BLOCK};

/// Where a chunk's ids and positions are staged inside the pinned input slot. The decode offsets
/// (`decode::PIN_*`) are untouched; a chunk's arrays live after the sequence meta rows.
pub const PIN_PF_IDS: usize = 1024;

/// The pinned slot a given engine needs: the decode step's fields plus one chunk's ids and
/// positions (the largest chunk it will ever run), plus the meta rows.
pub fn pinned_bytes(n_chunk: usize, n_seq: usize) -> usize {
    let meta = decode::PIN_META + n_seq * 16;
    let mtp_meta = decode::PIN_META_MTP + n_seq * 16;
    let chunk = PIN_PF_IDS + 8 * n_chunk.max(1);
    // Phase 10.4: the sampler's parameter block, penalty window, grammar mask and logprob staging all
    // live past the prefill layout, and `sample::PIN_END` is only reachable through an engine that may
    // sample. An engine that never samples never reserves it, but the slot is host memory, so one
    // number here keeps the two layouts from ever overlapping.
    decode::PIN_BYTES
        .max(meta)
        .max(mtp_meta)
        .max(chunk)
        .max(crate::sample::PIN_END)
}

/// Workgroup of `sn_attn_prefill_f32`: SN_APQ wavefronts, one per query row. Mirrors
/// `SN_ATTN_BLOCK` in `kernels/phase8.hip`; the launch grid's y dimension is `ceil(T / APQ)`.
pub const ATTN_QUERIES: usize = 16;
pub const ATTN_PREFILL_BLOCK: u32 = ATTN_QUERIES as u32 * 32;

/// One workgroup per v-head: `d_v` state rows x 4 lanes per row, exactly the Phase 7 decode shape
/// (`phase6::GDN_DECODE_NORM_BLOCK`), because it is the same register-resident state.
pub const GDN_CHUNK_BLOCK: u32 = crate::phase6::GDN_DECODE_NORM_BLOCK;

/// Everything in `kernels/phase8.hip` that reduces over `SN_BLOCK` threads.
pub const PHASE8_BLOCK: u32 = BLOCK;

pub const PHASE8_SPECS: &[(&str, DType, u32)] = &[
    ("sn_row_gather_q4_k_rows", DType::Any, PHASE8_BLOCK),
    // The AWQ image's token table: same per-element walk on planed `q4_ag128` rows, and a different
    // row stride (2144 B at k = 4096), so a separate kernel (`Docs/awq-plan.md` §7).
    ("sn_row_gather_q4_ag_rows", DType::Any, PHASE8_BLOCK),
    ("sn_qk_head_norm_rows_f32", DType::F32, PHASE8_BLOCK),
    ("sn_kv_append_rows", DType::Any, PHASE8_BLOCK),
    ("sn_attn_prefill_f32", DType::F32, ATTN_PREFILL_BLOCK),
    ("sn_gdn_conv_silu_rows_f32", DType::F32, PHASE8_BLOCK),
    ("sn_gdn_l2norm_rows_f32", DType::F32, PHASE8_BLOCK),
    ("sn_gdn_chunk_norm_f32", DType::F32, GDN_CHUNK_BLOCK),
    ("sn_sigmoid_rows_f32", DType::F32, PHASE8_BLOCK),
    // Phase 9 additions to this image: sample every row of a multi-token verify, and the GDN
    // rollback copy (the snapshot *write* lives inside the GDN chunk kernels above).
    ("sn_argmax_rows_f32", DType::Any, PHASE8_BLOCK),
    ("sn_gdn_copy_f32", DType::Any, PHASE8_BLOCK),
];

pub fn register_phase8(dev: &Device, reg: &mut KernelRegistry) -> Result<usize> {
    let mut n = 0;
    for (name, dtype, block) in PHASE8_SPECS {
        reg.register(
            dev,
            &crate::kernels::Key { name: (*name).to_string(), shape: vec![], dtype: *dtype },
            name,
            [*block, 1, 1],
        )?;
        n += 1;
    }
    Ok(n)
}

fn i(v: usize) -> crate::program::Arg {
    crate::program::Arg::I32(v as i32)
}
fn l(v: usize) -> crate::program::Arg {
    // The `long` parameters of the batched kernels (token strides, element counts) travel as U64,
    // exactly as the decode program passes them.
    crate::program::Arg::U64(v as u64)
}
fn f(v: f32) -> crate::program::Arg {
    crate::program::Arg::F32(v)
}

/// A tiled weight multiplication for a chunk: `Y[t*n + row] = W[row][k] . X[t*k + .]`.
///
/// `ld == k` is asserted rather than assumed: every activation buffer a GEMM reads is reserved with
/// a token stride equal to its feature count, and if that ever stopped being true the GEMM would
/// read the next token's row with no error anywhere (the same class of silent bug the `argc_` guard
/// exists for).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm(b: &mut Builder, label: &str, tensor: &str, x: usize, y: usize, k: usize, n: usize, t: usize) -> Result<()> {
    let (off, ty) = (b.weights)(tensor)?;
    let have = matches!(ty.as_str(), "q4_k" | "q6_k" | "f32" | "q4_ag128");
    // Phase 9: a *verify* chunk is 2-4 tokens. The tiled GEMM's reuse only starts to pay at T >= 8
    // (`gemm::pick_path` says as much, and §3.4 measures where its limit really is: the per-index
    // weight fill, not the arithmetic). For 2-4 tokens the right kernel is the streaming GEMV with
    // T activation rows, which reads the weights once and is bit-identical per token to the decode
    // GEMV (`gemm::rows_checks` asserts both). Which one a program gets is a compile-time flag on
    // the builder, never a run-time branch.
    if b.rows_gemv {
        let wpr = gemm::pick_warps(n, k, gemm::PICK_CUS);
        b.push(
            label,
            "gemv",
            &format!("gemv_{ty}_rows"),
            !have,
            gemm::gemv_grid(n, wpr),
            GEMV_BLOCK,
            0,
            vec![
                b.w_off(off),
                b.a(x),
                b.a(y),
                i(k),
                i(n),
                i(t),
                l(k),
                l(n),
                i(wpr),
            ],
        );
        return Ok(());
    }
    b.push(
        label,
        "gemm",
        &format!("gemm_{ty}"),
        !have,
        gemm::gemm_grid(n, t),
        GEMV_BLOCK,
        0,
        vec![b.w_off(off), b.a(x), b.a(y), i(k), i(n), i(t)],
    );
    Ok(())
}

/// What shape a chunk program takes. `t` alone is the Phase 8 prefill chunk; the Phase 9 fields turn
/// the same walk into a speculative **verify** step: same walk, same offsets, same kernels, with the
/// matmuls on the row-GEMV path, a GDN snapshot published at every token boundary, and a logits row
/// per position so the accept test can be run against the model's own tokens.
#[derive(Clone, Copy, Debug)]
pub struct ChunkOpts {
    pub t: usize,
    /// Row-GEMVs instead of the tiled GEMM (Phase 9 verify steps).
    pub rows_gemv: bool,
    /// Publish a GDN snapshot after token boundaries `0..n_bounds` (a verify uses `t - 1`).
    pub gdn_snap_bounds: usize,
    /// Compute logits for this many token rows (0 = the last row only, into `slots.head`).
    pub logit_rows: usize,
}

impl ChunkOpts {
    /// The Phase 8 prefill shape.
    pub fn prefill(t: usize) -> ChunkOpts {
        ChunkOpts { t, rows_gemv: false, gdn_snap_bounds: 0, logit_rows: 0 }
    }

    /// The Phase 9 verify shape: `t` candidate tokens, one weight pass, a snapshot per boundary, one
    /// logits row per position.
    pub fn verify(t: usize) -> ChunkOpts {
        let mut o = ChunkOpts { t, rows_gemv: true, gdn_snap_bounds: t.saturating_sub(1), logit_rows: t };
        // A bisect for the Phase 9 verify program, debug-only: each of the three Phase 9 options can
        // be turned off on its own, and each one leaves a *correct* forward (snapshots are needed
        // only for the rollback, the tiled GEMM is correct at any t, and a single argmax row is
        // enough to decide the a = 0 case). `sn run --draft 3` with one variable at a time is the
        // shortest path from "acceptance is zero" to a named kernel.
        if std::env::var_os("SN_VER_NOROWS").is_some() {
            o.rows_gemv = false;
        }
        if std::env::var_os("SN_VER_NOSNAP").is_some() {
            o.gdn_snap_bounds = 0;
        }
        if let Some(v) = std::env::var_os("SN_VER_ROWS") {
            o.logit_rows = v.to_string_lossy().parse().unwrap_or(o.logit_rows);
        }
        o
    }
}

/// Compile the forward for a chunk of `t` tokens, for one sequence's caches.
///
/// Structurally identical to [`decode::compile_with_caches`] except in the three ways described at
/// the top of this module; the trunk walk, the pre-norm/route/merge/seed/expose emissions and the
/// op-list type are the same code.
#[allow(clippy::too_many_arguments)]
pub fn compile_chunk(
    plan: &Plan,
    slots: &decode::Slots,
    bases: Bases,
    arena_bytes: usize,
    fusion: Fusion,
    weights: &dyn Fn(&str) -> Result<(u64, String)>,
    cache: &CacheArgs,
    t: usize,
) -> Result<ProgramSpec> {
    compile_chunk_opts(plan, slots, bases, arena_bytes, fusion, weights, cache, ChunkOpts::prefill(t))
}

/// The snapshot arguments for a verify program: where boundary 0 goes, and the **float-element**
/// stride to the next boundary slot. Reserved byte distances and kernel strides are different units,
/// and getting them wrong is not an error a kernel notices: the first program built with the byte
/// stride wrote boundary 1 ninety-two megabytes past the snapshot region - over the staged token ids
/// of the same program - and faulted fifty ops later in rope (`SN_DEBUG_OPS=1 SN_OPS_READ=1`). So the
/// furthest boundary any execution can reach is checked against the reservation here, at compile time.
fn gdn_snap_opts(cache: &CacheArgs, n_bounds: usize) -> Result<Option<decode::GdnSnap>> {
    if n_bounds == 0 {
        return Ok(None);
    }
    let g = cache.layout.geom.as_ref().ok_or_else(|| Error::msg("a verify program needs a cache geometry"))?;
    let sn = decode::GdnSnap {
        n_bounds,
        state: cache.layout.snapshot_state(cache.seq, 0)? as u64,
        conv: cache.layout.snapshot_conv(cache.seq, 0)? as u64,
        stride_state_f32: cache.layout.snapshot_state_stride_f32(cache.seq)?,
        stride_conv_f32: cache.layout.snapshot_conv_stride_f32(cache.seq)?,
        state_region: g.state_bytes(),
        conv_region: g.conv_bytes(),
    };
    // Worst case over the executions this program can reach: the last one, the last boundary, the
    // last byte of that boundary's region - all offsets in the caches arena.
    let last_exec = cache.layout.gdn_exec.len().saturating_sub(1);
    let last_bound = n_bounds - 1;
    for (what, base, region, stride) in
        [("state", sn.state, sn.state_region, sn.stride_state_f32), ("conv", sn.conv, sn.conv_region, sn.stride_conv_f32)]
    {
        let reach = base + (last_exec * region) as u64 + (last_bound * stride * 4) as u64 + region as u64;
        let end = cache.layout.snapshot_end(cache.seq)? as u64;
        if reach > end {
            return Err(Error::msg(format!(
                "{what}: a verify with {n_bounds} boundaries writes as far as offset {reach} of a sequence's caches, but its snapshot reservation ends at {end} - the slot stride is wrong, or the boundaries do not fit"
            )));
        }
    }
    Ok(Some(sn))
}

#[allow(clippy::too_many_arguments)]
pub fn compile_chunk_opts(
    plan: &Plan,
    slots: &decode::Slots,
    bases: Bases,
    arena_bytes: usize,
    fusion: Fusion,
    weights: &dyn Fn(&str) -> Result<(u64, String)>,
    cache: &CacheArgs,
    opts: ChunkOpts,
) -> Result<ProgramSpec> {
    let t = opts.t;
    // `t == 1` is allowed and exists for one reason: running the *chunk* program one token at a time
    // and comparing it to the decode program is how a wrong chunk gets bisected (`sn run --pp-check
    // --chunk 1`). It is not bit-identical to the decode program - a T = 1 tiled GEMM sums in a
    // different order than the GEMV - but it shares every offset, stride and grid the chunk does,
    // which is what makes the comparison informative.
    if t == 0 {
        return Err(Error::msg("compile_chunk needs at least one token"));
    }
    // The row GEMVs are the reason a verify step is bit-identical to a decode step, and they carry a
    // bounded number of token rows. Asking for more is not a slow path, it is a skipped launch that
    // leaves the previous numbers in the output - so refuse it here, where the answer is a message.
    if opts.rows_gemv && t > gemm::MAX_ROW_GEMV_ROWS {
        return Err(Error::msg(format!(
            "a verify program of {t} token rows needs more than gemm::MAX_ROW_GEMV_ROWS ({}) - raise it together with SN_ROWS_MAX in phase5.hip",
            gemm::MAX_ROW_GEMV_ROWS
        )));
    }
    let hp = &plan.hp;
    let dm = &hp.dims;
    let d = hp.n_embd;
    let mut b = Builder {
        ops: Vec::new(),
        inputs: Vec::new(),
        exec_ends: Vec::new(),
        cache: Some(cache),
        bases,
        slots: slots.clone(),
        fusion,
        weights,
        n_ffn: hp.n_ffn,
        n_route: dm.n_route,
        rms_eps: hp.rms_eps,
        mhc_iters: hp.mhc_iters,
        mhc_pre_scale: hp.mhc_pre_scale,
        mhc_fixed_identity: hp.mhc_fixed_identity,
        t,
        rows_gemv: opts.rows_gemv,
        gdn_snap: gdn_snap_opts(cache, opts.gdn_snap_bounds)?,
    };
    if std::env::var_os("SN_SNAP_DBG").is_some() && opts.gdn_snap_bounds > 0 {
        let g = cache.layout.geom.as_ref().unwrap();
        let e0 = cache.layout.gdn_exec[0];
        let e1 = *cache.layout.gdn_exec.last().unwrap();
        eprintln!("SNAPDBG t={} bounds={} state_base={} conv_base={} stride_state={} stride_conv={} region_state={} region_conv={}",
            t, opts.gdn_snap_bounds, cache.layout.snapshot_state(cache.seq,0).unwrap(), cache.layout.snapshot_conv(cache.seq,0).unwrap(),
            cache.layout.snapshot_state_stride(cache.seq).unwrap(), cache.layout.snapshot_conv_stride(cache.seq).unwrap(), g.state_bytes(), g.conv_bytes());
        eprintln!("SNAPDBG live e0 state={} conv={} last state={} conv={} conv_rows_stride={} kv_first={}",
            cache.layout.state(e0, cache.seq).unwrap(), cache.layout.conv(e0, cache.seq).unwrap(),
            cache.layout.state(e1, cache.seq).unwrap(), cache.layout.conv(e1, cache.seq).unwrap(),
            dm.qkv_width, cache.layout.kv_row(cache.layout.kv_exec[0], cache.seq, 0).unwrap());
    }

    // ---- input staging ---------------------------------------------------------------
    // One pinned copy for the meta rows (as in decode), and one each for the chunk's token ids and
    // positions. These are the only host writes a prefill step makes; the H2D nodes are part of the
    // captured graph, so a chunk of ids reaches the device inside the same single launch.
    let n_seq = cache.layout.geom.as_ref().map(|g| g.n_seq).unwrap_or(1);
    b.input_to("input:seq_meta", decode::PIN_META, bases.caches + cache.layout.meta as u64, n_seq * 16);
    b.input_to("input:ids", PIN_PF_IDS, bases.activations + slots.ids as u64, t * 4);
    b.input_to("input:pos", PIN_PF_IDS + 4 * t, bases.activations + slots.pos_rows as u64, t * 4);

    // ---- embedding: T rows in one launch ---------------------------------------------
    let (emb_off, emb_ty) = weights("token_embd.weight")?;
    let have_gather = matches!(emb_ty.as_str(), "q4_k" | "q4_ag128");
    b.push(
        "embd rows",
        "input",
        if emb_ty == "q4_ag128" { "sn_row_gather_q4_ag_rows" } else if have_gather { "sn_row_gather_q4_k_rows" } else { "row_gather_rows" },
        !have_gather,
        [((d / (PHASE8_BLOCK as usize * 16)).max(1)) as u32, t as u32, 1],
        PHASE8_BLOCK,
        0,
        vec![b.w_off(emb_off), b.a(slots.ids), b.a(slots.cur), i(d), l(d)],
    );

    // ---- the trunk -------------------------------------------------------------------
    let trunk = decode::trunk_executions(plan);
    for (n, &il) in trunk.iter().enumerate() {
        let ex = *plan.exec(il);
        let blk = ex.tensor_block;
        let tn = |role: &str| format!("blk.{blk}.{role}");
        let mhc = ex.mhc;
        let handoff: StreamHandoff = decode::stream_handoff(plan, &trunk, n);

        if handoff.seed {
            if handoff.expose_before_seed {
                b.expose_streams();
            }
            b.seed_streams(blk);
        }
        let x_src = if mhc {
            b.route("attn", &tn("hc_attn_fn.weight"), &tn("hc_attn_fn.bias"), blk);
            slots.route_in
        } else {
            slots.cur
        };
        // The folded pre-norm is a decode-side fusion that measurement rejected (driver's
        // `launchable_fusion`), and the GEMM has no fold at all: prefill is always unfolded.
        let h_src = if b.fusion.norm_into_gemv {
            x_src
        } else {
            b.rmsnorm(&format!("rmsnorm attn blk.{blk}"), x_src, &tn("attn_norm.weight"), slots.h, blk)?;
            slots.h
        };

        if ex.recurrent {
            gemm(&mut b, &format!("gemm qkv_gate blk.{blk}"), &tn("attn_qkv_gate.weight"), h_src, slots.qkvz, d, dm.qkv_width + d, t)?;
            gemm(
                &mut b,
                &format!("gemm beta_alpha blk.{blk}"),
                &tn("ssm_beta_alpha.weight"),
                h_src,
                slots.ba,
                d,
                2 * dm.n_v_heads,
                t,
            )?;
            // beta = sigmoid(beta_raw) for every token in the chunk. Row-strided, because the
            // fused buffer holds `beta | alpha` per token and alpha must stay raw.
            b.push(
                &format!("sigmoid beta blk.{blk}"),
                "silu",
                "sn_sigmoid_rows_f32",
                false,
                [grid1d(dm.n_v_heads)[0], t as u32, 1],
                PHASE8_BLOCK,
                0,
                vec![b.a(slots.ba), b.a(slots.ba), i(dm.n_v_heads), l(2 * dm.n_v_heads), l(2 * dm.n_v_heads)],
            );
            let g = b.gdn_opt(il);
            let (state_ptr, conv_ptr) = match g {
                Some((st, cv)) => (Some(b.ca_off(st)), Some(b.ca_off(cv))),
                None => (None, None),
            };
            let have_gdn = g.is_some();
            // The conv over the whole chunk: window read once, rewritten once, with the chunk's last
            // d_conv-1 inputs left in it - the state the next chunk (or a decode step) continues from.
            let (mut cnp, mut cnn, mut cns) = b.gdn_snap_args_conv(il);
            if std::env::var_os("SN_SNAP_NOCONV").is_some() { cnp = crate::program::Arg::U64(0); cnn = i(0); cns = crate::program::Arg::U64(0); }
            b.push(
                &format!("gdn conv blk.{blk}"),
                "recur",
                if have_gdn { "sn_gdn_conv_silu_rows_f32" } else { "gdn_conv_silu_rows" },
                !have_gdn,
                [((dm.qkv_width / PHASE8_BLOCK as usize).max(1)) as u32, 1, 1],
                PHASE8_BLOCK,
                0,
                vec![
                    b.a(slots.qkvz),
                    b.w(&tn("ssm_conv1d.weight"))?,
                    b.a(slots.conv_out),
                    match conv_ptr { Some(p) => p, None => crate::program::Arg::U64(0) },
                    i(dm.qkv_width),
                    i(hp.d_conv),
                    i(t),
                    l(dm.qkv_width + d),
                    l(dm.qkv_width),
                    l(dm.qkv_width),
                    cnp,
                    cnn,
                    cns,
                ],
            );
            b.push(
                &format!("gdn l2norm blk.{blk}"),
                "recur",
                if have_gdn { "sn_gdn_l2norm_rows_f32" } else { "gdn_l2norm_rows" },
                !have_gdn,
                // One workgroup per (token, head block): `sn_gdn_l2norm_rows_f32`'s body is the
                // decode kernel's with a token offset, so its grid is the decode grid stacked over
                // tokens. An earlier wavefront-per-head shape wanted grid.x = heads/8; leaving that
                // grid on the new kernel left 24 of 32 head blocks un-normalised per token and
                // showed up as a 1e-2 error from execution 0 onwards (`sn gpu pfstages --dump-ops`).
                [(2 * dm.n_k_heads) as u32, t as u32, 1],
                PHASE8_BLOCK,
                0,
                vec![b.a(slots.conv_out), b.a(slots.conv_out), i(dm.n_k_heads), i(dm.d_k), i(t), l(dm.qkv_width), l(dm.qkv_width), f(hp.rms_eps)],
            );
            // The delta rule across the chunk, state in registers, and the head's gated norm in the
            // same launch (the Phase 7 shape, widened). One launch per execution per chunk.
            let (mut snp, mut snn, mut sns) = b.gdn_snap_args(il);
            if std::env::var_os("SN_SNAP_NOSTATE").is_some() { snp = crate::program::Arg::U64(0); snn = i(0); sns = crate::program::Arg::U64(0); }
            // Two more bisect knobs for the same place: is it the *boundary offset* (all boundaries
            // write slot 0) or the per-execution region offset (only execution 0 publishes)?
            if std::env::var_os("SN_SNAP_STRIDE0").is_some() { sns = crate::program::Arg::U64(0); }
            if std::env::var_os("SN_SNAP_ONEEXEC").is_some() && il != plan.execs.iter().position(|e| e.recurrent).unwrap_or(usize::MAX) { snp = crate::program::Arg::U64(0); snn = i(0); sns = crate::program::Arg::U64(0); }
            if std::env::var_os("SN_SNAP_ARG").is_some() {
                for (k, a) in [("state", &snp), ("conv", &cnp)] {
                    if let crate::program::Arg::Ptr(p) = a {
                        eprintln!("SNAPARG {k} exec {il} base {p:#x} n {cnn:?} stride {sns:?}");
                    }
                }
            }
            b.push(
                &format!("gdn chunk+gate_norm blk.{blk}"),
                "recur",
                if have_gdn { "sn_gdn_chunk_norm_f32" } else { "gdn_chunk_norm" },
                !have_gdn,
                [dm.n_v_heads as u32, 1, 1],
                GDN_CHUNK_BLOCK,
                0,
                vec![
                    b.a(slots.conv_out),
                    b.a(slots.ba),
                    b.w(&tn("ssm_a"))?,
                    b.w(&tn("ssm_dt.bias"))?,
                    match state_ptr { Some(p) => p, None => crate::program::Arg::U64(0) },
                    b.w(&tn("ssm_norm.weight"))?,
                    b.a_off(slots.qkvz + 4 * dm.qkv_width),
                    b.a(slots.gdn_core),
                    i(t),
                    i(dm.d_v),
                    i(dm.d_k),
                    i(dm.n_k_heads),
                    i(dm.n_v_heads),
                    f(hp.rms_eps),
                    l(dm.qkv_width),
                    l(2 * dm.n_v_heads),
                    l(dm.qkv_width + d),
                    l(dm.n_v_heads * dm.d_v),
                    snp,
                    snn,
                    sns,
                ],
            );
            gemm(&mut b, &format!("gemm ssm_out blk.{blk}"), &tn("ssm_out.weight"), slots.gdn_core, slots.branch, dm.n_v_heads * dm.d_v, d, t)?;
        } else {
            attention_chunk(&mut b, hp, cache, il, blk, h_src, t)?;
        }

        if mhc {
            b.merge("attn", blk);
            // `Builder::ffn` is the decode FFN: with `multi_gemv` on it emits `sn_gemv_q4_k_pair`,
            // a kernel with no token dimension, so in a chunk it computed row 0 and left the other
            // tokens' branch stale. The mHC block reads that branch in `merge ffn`, which is why the
            // streams drifted for tokens >= 1 while `cur` - which is not updated by `merge` - stayed
            // exact until the first `mhc expose` re-read them. Same three steps, chunk-shaped.
            b.route("ffn", &tn("hc_ffn_fn.weight"), &tn("hc_ffn_fn.bias"), blk);
            let h2 = if b.fusion.norm_into_gemv {
                slots.route_in
            } else {
                b.rmsnorm(
                    &format!("rmsnorm post blk.{blk}"),
                    slots.route_in,
                    &tn("post_attention_norm.weight"),
                    slots.h,
                    blk,
                )?;
                slots.h
            };
            ffn_body_chunk(&mut b, blk, h2, t, d)?;
            b.merge("ffn", blk);
        } else {
            b.push(
                &format!("add residual attn blk.{blk}"),
                "add",
                "sn_add_f32",
                false,
                grid1d(d * t),
                BLOCK,
                0,
                vec![b.a(slots.cur), b.a(slots.branch), l(d * t)],
            );
            let h2 = if b.fusion.norm_into_gemv {
                slots.cur
            } else {
                b.rmsnorm(&format!("rmsnorm post blk.{blk}"), slots.cur, &tn("post_attention_norm.weight"), slots.h, blk)?;
                slots.h
            };
            ffn_body_chunk(&mut b, blk, h2, t, d)?;
            b.push(
                &format!("add residual ffn blk.{blk}"),
                "add",
                "sn_add_f32",
                false,
                grid1d(d * t),
                BLOCK,
                0,
                vec![b.a(slots.cur), b.a(slots.branch), l(d * t)],
            );
        }

        if handoff.expose_after {
            b.expose_streams();
        }
        b.exec_ends.push((il, b.ops.len()));
    }

    // ---- the head ---------------------------------------------------------------------
    // Default (prefill): one logits vector, for the final token of the chunk - the vocabulary-wide
    // matmul is a GEMV against that row, exactly the decode head.
    //
    // Phase 9 (`logit_rows > 0`): a logits row for **every** position the verify step ran. Acceptance
    // is decided against the model's own token at each drafted position, so a head that only computes
    // the last row cannot answer the question; the rows go to `slots.vlogits` (a row-strided buffer,
    // so one row-GEMV launch covers them all, one weight pass) and each row's argmax is written
    // straight into the pinned slot for the host to read - the no-readback sampling path, widened.
    if opts.logit_rows > 0 {
        let rows = opts.logit_rows;
        b.push(
            "rmsnorm output rows",
            "norm",
            "sn_rmsnorm_f32",
            false,
            [rows as u32, 1, 1],
            BLOCK,
            0,
            vec![b.a(slots.cur), b.w("output_norm.weight")?, b.a(slots.h), i(d), f(hp.rms_eps), i(1)],
        );
        let (off, ty) = weights("output.weight")?;
        let wpr = gemm::pick_warps(hp.vocab, d, gemm::PICK_CUS);
        b.push(
            "gemv output head rows",
            "head",
            &format!("gemv_{ty}_rows"),
            !matches!(ty.as_str(), "q4_k" | "q6_k" | "f32"),
            gemm::gemv_grid(hp.vocab, wpr),
            GEMV_BLOCK,
            0,
            vec![b.w_off(off), b.a(slots.h), b.a(slots.vlogits), i(d), i(hp.vocab), i(rows), l(d), l(hp.vocab), i(wpr)],
        );
        if bases.pinned != 0 {
            b.push(
                "sample argmax rows",
                "sample",
                "sn_argmax_rows_f32",
                false,
                [rows as u32, 1, 1],
                PHASE8_BLOCK,
                0,
                vec![b.a(slots.vlogits), i(hp.vocab), l(hp.vocab), i(rows), b.u_pin(bases.pinned + decode::PIN_SAMPLE as u64)],
            );
        }
        return Ok(ProgramSpec { ops: b.ops, inputs: b.inputs, fusion, arena_bytes, exec_ends: b.exec_ends });
    }
    let last = (t - 1) * d;
    b.push(
        "rmsnorm output",
        "norm",
        "sn_rmsnorm_f32",
        false,
        [1, 1, 1],
        BLOCK,
        0,
        vec![
            b.a_off(slots.cur + 4 * last),
            b.w("output_norm.weight")?,
            b.a(slots.h),
            i(d),
            f(hp.rms_eps),
            i(1),
        ],
    );
    b.gemv("gemv output head", "output.weight", slots.h, slots.head, d, hp.vocab, None, 0)?;
    if bases.pinned != 0 {
        b.push(
            "sample argmax",
            "sample",
            "sn_argmax_f32",
            false,
            [1, 1, 1],
            1024,
            0,
            vec![b.a(slots.head), i(hp.vocab), b.u_pin(bases.pinned + decode::PIN_SAMPLE as u64)],
        );
    }

    Ok(ProgramSpec {
        ops: b.ops,
        inputs: b.inputs,
        fusion,
        arena_bytes,
        exec_ends: b.exec_ends,
    })
}

/// One full-attention execution, chunk-shaped (§2.3): q/k/v (the `attn_q` half is the gate),
/// the Q/K head norms, RoPE with the IMROPE pairing, KV append, causal attention over the cache
/// prefix plus this chunk, the `sigmoid(g) *` gate, and `attn_output`.
///
/// This is the body of the prefill walk's non-recurrent branch, extracted because the MTP block
/// (§2.8) *is* a full-attention block: `blk.56` carries `attn_q`/`attn_k`/`attn_v`/`attn_q_norm`/
/// `attn_k_norm`/`attn_output`/`ffn_*` exactly like `blk.3`, so the draft program is written by
/// calling this at `t = 1` rather than by a second spelling of the same twenty launches. One
/// emission site means the trunk and the draft cannot drift apart (design-plan §8).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_chunk(
    b: &mut Builder,
    hp: &sn_core::plan::Hyperparams,
    cache: &CacheArgs,
    il: usize,
    blk: usize,
    h_src: usize,
    t: usize,
) -> Result<()> {
    let dm = &hp.dims;
    let d = hp.n_embd;
    let slots = &b.slots.clone();
    let tn = |role: &str| format!("blk.{blk}.{role}");
    for (role, slot, rows) in
        [("attn_q.weight", slots.qg, dm.n_q * 2), ("attn_k.weight", slots.k, dm.n_kv), ("attn_v.weight", slots.v, dm.n_kv)]
    {
        gemm(b, format!("gemm {role} blk.{blk}").as_str(), tn(role).as_str(), h_src, slot, d, rows, t)?;
    }
    b.push(
        &format!("qk head norm blk.{blk}"),
        "norm",
        "sn_qk_head_norm_rows_f32",
        false,
        [dm.attn_n_q_heads as u32 + dm.attn_n_kv_heads as u32, t as u32, 1],
        PHASE8_BLOCK,
        0,
        vec![
            b.a(slots.qg),
            b.w(&tn("attn_q_norm.weight"))?,
            b.a(slots.k),
            b.w(&tn("attn_k_norm.weight"))?,
            i(dm.attn_n_q_heads),
            i(dm.attn_n_kv_heads),
            i(dm.attn_d_head),
            i(2 * dm.attn_d_head),
            l(dm.n_q * 2),
            l(dm.n_kv),
            f(hp.rms_eps),
        ],
    );
    let pairing = if hp.arch == "sensenova_loop" { 1 } else { 0 };
    // `token_stride` here is the buffer's per-token stride, which for `attn_q`'s output is
    // `n_q * 2` because every head carries a gate half. The decode program passes `dm.n_q`
    // and is never wrong only because T = 1 reads row 0; a chunk reads every row, and the
    // mistake shows up as a plausible forward whose logits are ~0.3 off.
    for (label, slot, head_stride, token_stride, heads) in [
        ("q", slots.qg, 2 * dm.attn_d_head, dm.n_q * 2, dm.attn_n_q_heads),
        ("k", slots.k, dm.attn_d_head, dm.n_kv, dm.attn_n_kv_heads),
    ] {
        b.push(
            &format!("rope {label} blk.{blk}"),
            "rope",
            "sn_rope_inplace_f32",
            false,
            [heads as u32, t as u32, 1],
            (hp.n_rot / 2) as u32,
            0,
            vec![
                b.a(slot),
                b.a(slots.cos),
                b.a(slots.sin),
                b.a(slots.pos_rows),
                i(hp.n_rot / 2),
                i(hp.n_rot),
                i(head_stride),
                l(token_stride),
                i(pairing),
            ],
        );
    }
    let g = b.kv_opt(il);
    let have_kv = g.is_some();
    let (kv_ptr, row_bytes, kind_code) = match g {
        Some(kv) => (Some(b.ca_off(kv)), b.kv_row_bytes(), cache.kind_code()),
        None => (None, 0, 0),
    };
    let len_arg = b.len_arg();
    // Append the chunk's rows first: the attention below reads a prefix of the cache, so the
    // chunk's own rows have to be in it. `sn_kv_append_rows` derives the first row from the
    // device-side length minus T, which is why one captured graph serves any prefix length.
    b.push(
        &format!("kv append blk.{blk}"),
        "recur",
        if have_kv { "sn_kv_append_rows" } else { "kv_append_rows" },
        !have_kv,
        [1, t as u32, 1],
        PHASE8_BLOCK,
        0,
        vec![
            b.a(slots.k),
            b.a(slots.v),
            match kv_ptr { Some(p) => p, None => crate::program::Arg::U64(0) },
            len_arg,
            i(t),
            i(dm.n_kv),
            l(dm.n_kv),
            l(dm.n_kv),
            i(row_bytes),
            i(2 * row_bytes),
            i(kind_code),
        ],
    );
    b.push(
        &format!("attn prefill blk.{blk}"),
        "recur",
        if have_kv { "sn_attn_prefill_f32" } else { "attn_prefill_f32" },
        !have_kv,
        [dm.attn_n_q_heads as u32, t.div_ceil(ATTN_QUERIES) as u32, 1],
        ATTN_PREFILL_BLOCK,
        0,
        vec![
            b.a(slots.qg),
            match kv_ptr { Some(p) => p, None => crate::program::Arg::U64(0) },
            b.a(slots.attn_out),
            len_arg,
            i(dm.attn_n_q_heads),
            i(dm.attn_n_kv_heads),
            i(dm.attn_d_head),
            i(2 * dm.attn_d_head),
            i(dm.n_kv),
            i(row_bytes),
            i(2 * row_bytes),
            i(kind_code),
            f(1.0 / (dm.attn_d_head as f32).sqrt()),
            i(t),
            l(dm.n_q * 2),
            l(dm.n_q),
        ],
    );
    let gated = if b.fusion.gate_into_gemv { slots.attn_out } else { slots.attn_gated };
    if !b.fusion.gate_into_gemv {
        b.push(
            &format!("gate norm blk.{blk}"),
            "gate",
            "sn_attn_gate_norm_f32",
            false,
            [grid1d(dm.n_q)[0], t as u32, 1],
            PHASE8_BLOCK,
            0,
            vec![
                b.a(slots.attn_out),
                b.a(slots.qg),
                b.a(slots.attn_gated),
                i(dm.attn_d_head),
                i(2 * dm.attn_d_head),
                i(dm.attn_d_head),
                l(dm.n_q),
                l(dm.n_q),
                l(dm.n_q * 2),
                l(dm.n_q),
            ],
        );
    }
    gemm(b, format!("gemm attn_output blk.{blk}").as_str(), tn("attn_output.weight").as_str(), gated, slots.branch, dm.n_q, d, t)?;
    Ok(())
}

/// gate/up, the SwiGLU intermediate, and down — the chunk form of [`Builder::ffn_body`] (which
/// stays a decode step's GEMVs). The mHC route and the norms are shared; only the matmuls and the
/// element widths change.
pub(crate) fn ffn_body_chunk(b: &mut Builder, blk: usize, h: usize, t: usize, d: usize) -> Result<()> {
    let ffn = b.n_ffn;
    let g = format!("blk.{blk}.ffn_gate.weight");
    let u = format!("blk.{blk}.ffn_up.weight");
    let dn = format!("blk.{blk}.ffn_down.weight");
    gemm(b, &format!("gemm ffn_gate blk.{blk}"), &g, h, b.slots.ffn_g, d, ffn, t)?;
    gemm(b, &format!("gemm ffn_up blk.{blk}"), &u, h, b.slots.ffn_u, d, ffn, t)?;
    b.push(
        &format!("silu_mul blk.{blk}"),
        "silu",
        "sn_silu_mul_f32",
        false,
        grid1d(ffn * t),
        BLOCK,
        0,
        vec![b.a(b.slots.ffn_g), b.a(b.slots.ffn_u), b.a(b.slots.ffn_act), l(ffn * t)],
    );
    gemm(b, &format!("gemm ffn_down blk.{blk}"), &dn, b.slots.ffn_act, b.slots.branch, ffn, d, t)
}

/// The chunk lengths a prompt of `n` tokens breaks into at `chunk`: `chunk` each, then the
/// remainder. Exposed so the engine, the tests and the CLI agree on what a prompt's chunk sequence
/// is, and so `sn bench pp` can report the shape it measured.
pub fn chunk_lengths(n: usize, chunk: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut left = n;
    while left > 0 {
        let c = chunk.min(left);
        out.push(c);
        left -= c;
    }
    out
}

// ==============================================================================================
// The Phase 8 kernel checks (design-plan §6 P4: "every GPU kernel lands with a diff against
// Phase 2's reference tensors"). Each chunked kernel is compared against the **per-token oracle**
// the decode path is checked against, applied T times: the claim being tested is precisely that
// batching changes the schedule and not the arithmetic.
// ==============================================================================================

use sn_core::oracle;

use crate::check::{Check, Harness};
use crate::kernels::Kernel;

/// The Phase 8 kernels, resolved from the registry.
#[derive(Clone, Copy, Debug)]
pub struct ChunkKernels {
    pub gather: Kernel,
    /// The AWQ image's multi-row embedding gather.
    pub gather_q4_ag: Kernel,
    pub qk_norm: Kernel,
    pub kv_append: Kernel,
    pub attn: Kernel,
    pub conv: Kernel,
    pub l2norm: Kernel,
    pub gdn: Kernel,
    pub sigmoid: Kernel,
}

impl ChunkKernels {
    pub fn resolve(reg: &KernelRegistry) -> Result<ChunkKernels> {
        let g = |name: &str| -> Result<Kernel> {
            reg.find(name, &[], DType::F32)
                .or_else(|| reg.find(name, &[], DType::Any))
                .copied()
                .ok_or_else(|| Error::msg(format!("{name} is not registered (run register_phase8)")))
        };
        Ok(ChunkKernels {
            gather: g("sn_row_gather_q4_k_rows")?,
            gather_q4_ag: g("sn_row_gather_q4_ag_rows")?,
            qk_norm: g("sn_qk_head_norm_rows_f32")?,
            kv_append: g("sn_kv_append_rows")?,
            attn: g("sn_attn_prefill_f32")?,
            conv: g("sn_gdn_conv_silu_rows_f32")?,
            l2norm: g("sn_gdn_l2norm_rows_f32")?,
            gdn: g("sn_gdn_chunk_norm_f32")?,
            sigmoid: g("sn_sigmoid_rows_f32")?,
        })
    }
}

fn score(name: &str, got: &[f32], want: &[f32], gate: f64) -> Check {
    Check { name: name.to_string(), against: "oracle(T)", n: got.len(), nmse: oracle::nmse(got, want), max_abs: oracle::max_abs(got, want), gate }
}

fn le32(v: i32) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

/// Check inputs in the range the checkpoint actually produces: an unbounded `pattern` value in
/// `ssm_a` or `beta` makes `exp(gate)` overflow, and the check would then score an inf.
fn scaled(v: Vec<f32>) -> Vec<f32> {
    v.iter().map(|x| x * 0.05).collect()
}

/// `ssm_a` is stored as `-exp(A_log)`, i.e. always negative (§2.4).
fn neg_scaled(v: Vec<f32>) -> Vec<f32> {
    v.iter().map(|x| -x.abs() * 0.05 - 0.01).collect()
}

fn kind_code(k: &str) -> usize {
    match k {
        "f16" => 0,
        "q8_0" => 1,
        _ => 2,
    }
}

/// Every chunked kernel against the per-token oracle, on the checkpoint's real geometry.
#[allow(clippy::too_many_arguments)]
pub fn chunk_checks(k: &ChunkKernels, p6: &crate::phase6::Phase6, h: &mut Harness, dims: &sn_core::plan::Dims, d_conv: usize, rms_eps: f32) -> Result<Vec<Check>> {
    let mut out: Vec<Check> = Vec::new();
    let d = 4096usize; // the embedding width the gather is used at

    // ---- embedding rows -----------------------------------------------------------------
    {
        // The `q4_ag128` version (AWQ image): three rows of a planed token table, expected values
        // from `dq::q4ag_dequant` on the file's own bytes. Gate is equality - `(q - zp) * f16scale`
        // is exact in f32, so a differing value is a defect (same rule as `sn gpu dq`).
        use sn_core::dq;
        let t = 3usize;
        let nb = d / dq::Q4AG_BLOCK;
        let rb = nb * dq::Q4AG_BYTES;
        let bytes = t * rb;
        let raw: Vec<u8> = (0..bytes).map(|i| (i as u64).wrapping_mul(2654435761) as u8 >> 1).collect();
        let mut raw = raw;
        for b in 0..(t * nb) {
            let scale: u16 = if b % 2 == 0 { 0x2CCD } else { 0x3C00 };
            let at = b * dq::Q4AG_BYTES;
            raw[at + dq::Q4AG_SCALE] = (scale & 0xFF) as u8;
            raw[at + dq::Q4AG_SCALE + 1] = (scale >> 8) as u8;
            raw[at + dq::Q4AG_ZP] = (b % 16) as u8;
        }
        let w = h.alloc(bytes)?;
        let mut planes = Vec::new();
        for r in 0..t {
            // Each row is planed on its own, exactly as `Substrate::upload_weights` planes a tensor.
            let mut plane = vec![0u8; rb];
            dq::q4ag_split(&raw[r * rb..(r + 1) * rb], d, &mut plane)?;
            h.put_bytes(w + r * rb, &plane)?;
            planes.push(plane);
        }
        let ids = h.alloc(t * 4)?;
        for (row, id) in [2u32, 0, 1].iter().enumerate() {
            h.put_bytes(ids + row * 4, &id.to_le_bytes())?;
        }
        let y = h.alloc(t * d * 4)?;
        h.run("gather_rows_q4_ag", &k.gather_q4_ag, [1, t as u32, 1], 0, &[h.addr(w), h.addr(ids), h.addr(y), i(d), l(d)])?;
        for (row, id) in [2u32, 0, 1].iter().enumerate() {
            let src = &raw[(*id as usize) * rb..(*id as usize + 1) * rb];
            let mut want = vec![0f32; d];
            for b in 0..nb {
                let blk = &src[b * dq::Q4AG_BYTES..b * dq::Q4AG_BYTES + dq::Q4AG_BYTES];
                dq::q4ag_dequant(blk, &mut want[b * dq::Q4AG_BLOCK..][..dq::Q4AG_BLOCK]);
            }
            let got = h.get_f32(y + row * d * 4, d)?;
            out.push(score(&format!("row_gather_q4_ag_rows[{row}]"), &got, &want, 0.0));
        }
    }

    {
        let t = 3usize;
        let bytes = 3 * (d / 256) * 144;
        let w = h.alloc(bytes)?;
        let raw: Vec<u8> = (0..bytes).map(|i| (i as u64).wrapping_mul(2654435761) as u8 >> 1).collect();
        h.zero()?;
        h.put_bytes(w, &raw)?;
        let ids = h.alloc(t * 4)?;
        for (row, id) in [2u32, 0, 1].iter().enumerate() {
            h.put_bytes(ids + row * 4, &id.to_le_bytes())?;
        }
        let y = h.alloc(t * d * 4)?;
        h.run("gather_rows", &k.gather, [1, t as u32, 1], 0, &[h.addr(w), h.addr(ids), h.addr(y), i(d), l(d)])?;
        for (row, id) in [2u32, 0, 1].iter().enumerate() {
            let start = (*id as usize) * (d / 256) * 144;
            let want = oracle::row_gather_q4k(&raw[start..start + (d / 256) * 144], d);
            let got = h.get_f32(y + row * d * 4, d)?;
            out.push(score(&format!("row_gather_rows[{row}]"), &got, &want, 1e-9));
        }
    }

    // ---- sigmoid rows: only the beta half of the fused buffer ----------------------------
    {
        let t = 5usize;
        let nv = dims.n_v_heads;
        let x = h.alloc(t * 2 * nv * 4)?;
        let src: Vec<f32> = oracle::pattern(7, t * 2 * nv);
        h.zero()?;
        h.put_f32(x, &src)?;
        h.run("sigmoid_rows", &k.sigmoid, [1, t as u32, 1], 0, &[h.addr(x), h.addr(x), i(nv), l(2 * nv), l(2 * nv)])?;
        let got = h.get_f32(x, t * 2 * nv)?;
        let mut want = src.clone();
        for r in 0..t {
            for c in 0..nv {
                want[r * 2 * nv + c] = 1.0 / (1.0 + (-src[r * 2 * nv + c]).exp());
            }
        }
        out.push(score("sigmoid_rows(beta half only)", &got, &want, 1e-9));
    }

    // ---- Q/K head norms over a chunk -----------------------------------------------------
    {
        let (nqh, nkh, hd) = (dims.attn_n_q_heads, dims.attn_n_kv_heads, dims.attn_d_head);
        let t = 4usize;
        let qs = 2 * hd;
        let qg = h.alloc(t * dims.n_q * 2 * 4)?;
        let kx = h.alloc(t * dims.n_kv * 4)?;
        let qw = h.alloc(hd * 4)?;
        let kw = h.alloc(hd * 4)?;
        h.zero()?;
        let qall: Vec<f32> = (0..t).flat_map(|_| oracle::pattern(11, dims.n_q * 2)).collect();
        h.put_f32(qg, &qall)?;
        h.put_f32(kx, &oracle::pattern(13, t * dims.n_kv))?;
        h.put_f32(qw, &oracle::pattern(17, hd))?;
        h.put_f32(kw, &oracle::pattern(19, hd))?;
        h.run(
            "qk_head_norm_rows",
            &k.qk_norm,
            [(nqh + nkh) as u32, t as u32, 1],
            0,
            &[h.addr(qg), h.addr(qw), h.addr(kx), h.addr(kw), i(nqh), i(nkh), i(hd), i(qs), l(dims.n_q * 2), l(dims.n_kv), f(rms_eps)],
        )?;
        let got_q = h.get_f32(qg, t * dims.n_q * 2)?;
        let got_k = h.get_f32(kx, t * dims.n_kv)?;
        let src_q: Vec<f32> = qall.clone();
        for r in 0..t {
            let (wq, wk) = oracle::qk_head_norm(
                &src_q[r * dims.n_q * 2..r * dims.n_q * 2 + dims.n_q * 2],
                &oracle::pattern(17, hd),
                &oracle::pattern(13, t * dims.n_kv)[r * dims.n_kv..(r + 1) * dims.n_kv],
                &oracle::pattern(19, hd),
                nqh,
                nkh,
                hd,
                qs,
                rms_eps,
            );
            out.push(score(&format!("qk_head_norm_rows[{r}] q"), &got_q[r * dims.n_q * 2..(r + 1) * dims.n_q * 2], &wq, 1e-9));
            out.push(score(&format!("qk_head_norm_rows[{r}] k"), &got_k[r * dims.n_kv..(r + 1) * dims.n_kv], &wk, 1e-9));
        }
    }

    // ---- conv + SiLU over a chunk, with the window carried ------------------------------
    {
        let ch = dims.qkv_width;
        let t = 17usize; // not a multiple of anything
        let qkv = h.alloc(t * ch * 4)?;
        let cw = h.alloc(ch * d_conv * 4)?;
        let st = h.alloc((d_conv - 1) * ch * 4)?;
        let o = h.alloc(t * ch * 4)?;
        h.zero()?;
        h.put_f32(cw, &oracle::pattern(23, ch * d_conv))?;
        let mut window = vec![0.0f32; (d_conv - 1) * ch];
        let mut src: Vec<f32> = Vec::with_capacity(t * ch);
        for r in 0..t {
            let row = oracle::pattern(29 + r as u64, ch);
            h.put_f32(qkv + r * ch * 4, &row)?;
            src.extend_from_slice(&row);
        }
        // Phase 9: the mid-chunk snapshot publish, checked here rather than only in a program. This
        // is the write that faults at boundary >= 1 in the engine (`Docs/bench.md` §8.4), and the
        // Phase 8 lesson applies in both directions: a program that is right says nothing about the
        // kernel at the addresses the *engine* passes, and a kernel check is the only thing that can
        // say so.
        let nb = t.saturating_sub(1);
        let snap = h.alloc((d_conv - 1) * ch * nb.max(1) * 4)?;
        h.run("conv_rows", &k.conv, [((ch / 256).max(1)) as u32, 1, 1], 0, &[
            h.addr(qkv), h.addr(cw), h.addr(o), h.addr(st), i(ch), i(d_conv), i(t), l(ch), l(ch), l(ch),
            h.addr(snap), i(nb), l((d_conv - 1) * ch),
        ])?;
        let cwb = oracle::pattern(23, ch * d_conv);
        let mut want: Vec<f32> = Vec::with_capacity(t * ch);
        let mut windows: Vec<Vec<f32>> = Vec::new();
        for r in 0..t {
            let (o_row, next) = oracle::gdn_conv_silu(&src[r * ch..(r + 1) * ch], &cwb, &window, d_conv);
            window = next;
            windows.push(window.clone());
            want.extend_from_slice(&o_row);
        }
        let got = h.get_f32(o, t * ch)?;
        out.push(score("gdn_conv_silu_rows(out)", &got, &want, 1e-9));
        let got_st = h.get_f32(st, (d_conv - 1) * ch)?;
        out.push(score("gdn_conv_silu_rows(state carried)", &got_st, &window, 1e-9));
        // One row per boundary: the conv window as it stood after that token, not after the chunk.
        for b in 0..nb {
            let got_sn = h.get_f32(snap + b * (d_conv - 1) * ch * 4, (d_conv - 1) * ch)?;
            out.push(score(&format!("gdn_conv_silu_rows(snapshot at boundary {b})"), &got_sn, &windows[b], 1e-9));
        }
    }

    // ---- GDN q/k L2 norm over a chunk ----------------------------------------------------
    {
        let ch = dims.qkv_width;
        let t = 5usize;
        let nb = 2 * dims.n_k_heads * dims.d_k; // the q and k halves of one row
        let srcbuf = h.alloc(t * ch * 4)?;
        let obuf = h.alloc(t * ch * 4)?;
        h.zero()?;
        let mut src: Vec<f32> = Vec::new();
        for r in 0..t {
            let row = oracle::pattern(31 + r as u64, ch);
            h.put_f32(srcbuf + r * ch * 4, &row)?;
            src.extend_from_slice(&row);
        }
        h.run("l2norm_rows", &k.l2norm, [(2 * dims.n_k_heads) as u32, t as u32, 1], 0, &[
            h.addr(srcbuf), h.addr(obuf), i(dims.n_k_heads), i(dims.d_k), i(t), l(ch), l(ch), f(rms_eps),
        ])?;
        // The kernel's contract is the q and k halves of each row; the z half is not its to write,
        // so the comparison is over the region it owns (the decode cross-check below covers the
        // same elements against a kernel Phase 6 already proved).
        let got = h.get_f32(obuf, t * ch)?;
        let mut want: Vec<f32> = Vec::new();
        let mut srcqk: Vec<f32> = Vec::new();
        for r in 0..t {
            want.extend_from_slice(&oracle::gdn_l2norm(&src[r * ch..r * ch + nb], dims.d_k, rms_eps));
            srcqk.extend_from_slice(&src[r * ch..r * ch + nb]);
            for c in 0..nb {
                let _ = srcqk[c];
            }
        }
        let mut gotqk: Vec<f32> = Vec::new();
        for r in 0..t {
            gotqk.extend_from_slice(&got[r * ch..r * ch + nb]);
        }
        out.push(score("gdn_l2norm_rows(q,k halves)", &gotqk, &want, 1e-9));
        // Kernel against kernel: `sn_gdn_l2norm_f32` is the Phase 6 decode kernel, already proven
        // against this same oracle. Separate output buffers on both sides: an in-place read here
        // would normalize values the previous kernel already normalized.
        for r in 0..t {
            let refb = h.alloc(nb * 4)?;
            h.run("l2norm_decode_row", &p6.gdn_l2norm, [(2 * dims.n_k_heads) as u32, 1, 1], 0, &[
                h.addr(srcbuf + r * ch * 4), h.addr(refb), i(dims.d_k), f(rms_eps),
            ])?;
            let ref_row = h.get_f32(refb, nb)?;
            out.push(score(&format!("gdn_l2norm_rows vs sn_gdn_l2norm_f32 (token {r})"), &got[r * ch..r * ch + nb], &ref_row, 1e-12));
        }
    }

    // ---- the delta rule across a chunk, state carried ------------------------------------
    {
        let (nk, nv, dk, dv) = (dims.n_k_heads, dims.n_v_heads, dims.d_k, dims.d_v);
        let ch = dims.qkv_width;
        let t = 6usize;
        let conv = h.alloc(t * ch * 4)?;
        let ba = h.alloc(t * 2 * nv * 4)?;
        let sa = h.alloc(nv * 4)?;
        let dtb = h.alloc(nv * 4)?;
        let nw = h.alloc(dv * 4)?;
        let z = h.alloc(t * nv * dv * 4)?;
        let st = h.alloc(nv * dv * dk * 4)?;
        let o = h.alloc(t * nv * dv * 4)?;
        // Phase 9: the state published at every token boundary inside the chunk. Same reasoning as
        // the conv check above - the engine's verify program faults in this write, and only a kernel
        // check at the addresses an engine would pass can say whether the kernel or the caller is
        // wrong.
        let nb = t.saturating_sub(1);
        let sn = h.alloc(nv * dv * dk * nb.max(1) * 4)?;
        h.zero()?;
        let mut src: Vec<f32> = Vec::new();
        for r in 0..t {
            let row = oracle::pattern(37 + r as u64, ch);
            h.put_f32(conv + r * ch * 4, &row)?;
            src.extend_from_slice(&row);
            h.put_f32(ba + r * 2 * nv * 4, &scaled(oracle::pattern(41 + r as u64, 2 * nv)))?;
            h.put_f32(z + r * nv * dv * 4, &oracle::pattern(43 + r as u64, nv * dv))?;
        }
        let sab = neg_scaled(oracle::pattern(47, nv));
        let dtb2 = scaled(oracle::pattern(53, nv));
        h.put_f32(sa, &sab)?;
        h.put_f32(dtb, &dtb2)?;
        h.put_f32(nw, &oracle::pattern(59, dv))?;
        h.run("gdn_chunk", &k.gdn, [nv as u32, 1, 1], 0, &[
            h.addr(conv), h.addr(ba), h.addr(sa), h.addr(dtb), h.addr(st), h.addr(nw), h.addr(z), h.addr(o),
            i(t), i(dv), i(dk), i(nk), i(nv), f(rms_eps), l(ch), l(2 * nv), l(nv * dv), l(nv * dv),
            h.addr(sn), i(nb), l(nv * dv * dk),
        ])?;
        // The same recurrence, one token at a time, through the decode oracle.
        let mut state = vec![0.0f32; nv * dv * dk];
        let mut states: Vec<Vec<f32>> = Vec::new();
        let mut want: Vec<f32> = Vec::new();

        let nwb = oracle::pattern(59, dv);
        for r in 0..t {
            let (ns, core) = oracle::gdn_decode_step(
                &src[r * ch..(r + 1) * ch],
                &scaled(oracle::pattern(41 + r as u64, 2 * nv)),
                &sab,
                &dtb2,
                &state,
                nv,
                dv,
                dk,
                nk,
            );
            state = ns;
            states.push(state.clone());
            want.extend_from_slice(&oracle::gdn_gate_norm(&core, &nwb, &oracle::pattern(43 + r as u64, nv * dv), dv, rms_eps));
        }
        let got = h.get_f32(o, t * nv * dv)?;
        out.push(score("gdn_chunk_norm(out)", &got, &want, 1e-6));
        let got_st = h.get_f32(st, nv * dv * dk)?;
        out.push(score("gdn_chunk_norm(state carried)", &got_st, &state, 1e-6));
        // One row per boundary, which is what a speculative verify has to be able to roll back to.
        for b in 0..nb {
            let got_sn = h.get_f32(sn + b * nv * dv * dk * 4, nv * dv * dk)?;
            out.push(score(&format!("gdn_chunk_norm(snapshot at boundary {b})"), &got_sn, &states[b], 1e-6));
        }
    }

    // ---- KV append rows + prefill attention, with a prefix ------------------------------
    {
        let (nqh, nkh, hd) = (dims.attn_n_q_heads, dims.attn_n_kv_heads, dims.attn_d_head);
        let values = dims.n_kv;
        for kind in ["f16", "q8_0"] {
            let row_bytes = crate::cache::KvKind::parse(kind)?.row_bytes(values);
            let (pre, t) = (8usize, 20usize); // prefix and chunk, neither a tile multiple
            let region = h.alloc((pre + t) * 2 * row_bytes + 64)?;
            let lenp = h.alloc(4)?;
            let kx = h.alloc(t * values * 4)?;
            let vx = h.alloc(t * values * 4)?;
            let qg = h.alloc(t * dims.n_q * 2 * 4)?;
            let ao = h.alloc(t * dims.n_q * 4)?;
            h.zero()?;
            let mut rows_k: Vec<Vec<f32>> = Vec::new();
            let mut rows_v: Vec<Vec<f32>> = Vec::new();
            for r in 0..(pre + t) {
                // K is always the 101+ pattern, V always the 201+ one: the chunk's rows go through
                // the append kernel's inputs, the prefix rows were appended by the earlier loop.
                let (ks, vs) = (oracle::pattern(101 + r as u64, values), oracle::pattern(201 + r as u64, values));
                let (ks, vs) = (oracle::kv_unpack(kind, &oracle::kv_pack(kind, &ks), values), oracle::kv_unpack(kind, &oracle::kv_pack(kind, &vs), values));
                if r >= pre {
                    let j = r - pre;
                    h.put_f32(kx + j * values * 4, &ks)?;
                    h.put_f32(vx + j * values * 4, &vs)?;
                }
                rows_k.push(ks);
                rows_v.push(vs);
            }
            // The prefix rows go through the same append kernel, one block of `pre`.
            for r in 0..pre {
                h.put_f32(kx, &rows_k[r])?;
                h.put_f32(vx, &rows_v[r])?;
                h.put_bytes(lenp, &le32(r as i32 + 1))?;
                h.run("kv_append_rows(prefix)", &k.kv_append, [1, 1, 1], 0, &[
                    h.addr(kx), h.addr(vx), h.addr(region), h.addr(lenp), i(1), i(values), l(values), l(values), i(row_bytes), i(2 * row_bytes), i(kind_code(kind)),
                ])?;
            }
            h.put_bytes(lenp, &le32((pre + t) as i32))?;
            h.run("kv_append_rows(chunk)", &k.kv_append, [1, t as u32, 1], 0, &[
                h.addr(kx), h.addr(vx), h.addr(region), h.addr(lenp), i(t), i(values), l(values), l(values), i(row_bytes), i(2 * row_bytes), i(kind_code(kind)),
            ])?;
            let qin: Vec<f32> = (0..t).flat_map(|j| oracle::pattern(301 + j as u64, dims.n_q * 2)).collect();
            h.put_f32(qg, &qin)?;
            h.run("attn_prefill", &k.attn, [nqh as u32, t.div_ceil(ATTN_QUERIES) as u32, 1], 0, &[
                h.addr(qg), h.addr(region), h.addr(ao), h.addr(lenp), i(nqh), i(nkh), i(hd), i(2 * hd), i(values), i(row_bytes), i(2 * row_bytes), i(kind_code(kind)),
                f(1.0f32 / (hd as f32).sqrt()), i(t), l(dims.n_q * 2), l(dims.n_q),
            ])?;
            // Same KV region, same q row, the decode kernel, one query at a time.
            let qrow = h.alloc(dims.n_q * 2 * 4)?;
            let ao2 = h.alloc(dims.n_q * 4)?;
            for j in 0..t {
                h.put_f32(qrow, &qin[j * dims.n_q * 2..(j + 1) * dims.n_q * 2])?;
                h.put_bytes(lenp, &le32((pre + j + 1) as i32))?;
                h.run("attn_decode_row", &p6.attn_decode, [nqh as u32, 1, 1], 0, &[
                    h.addr(qrow), h.addr(region), h.addr(ao2), h.addr(lenp), i(nqh), i(nkh), i(hd), i(2 * hd), i(values), i(row_bytes), i(2 * row_bytes), i(kind_code(kind)),
                    f(1.0f32 / (hd as f32).sqrt()),
                ])?;
                let ref_out = h.get_f32(ao2, dims.n_q)?;
                let got_out = h.get_f32(ao + j * dims.n_q * 4, dims.n_q)?;
                out.push(score(&format!("attn_prefill[{kind}] tok {j} vs sn_attn_decode_f32"), &got_out, &ref_out, 1e-10));
            }
        }
    }
    Ok(out)
}
