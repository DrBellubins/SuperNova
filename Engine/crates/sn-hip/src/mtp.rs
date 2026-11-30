//! Phase 9: the MTP block as a second captured program — the draft half of speculative decoding.
//!
//! design-plan §2.8, verbatim:
//!
//! ```text
//!   h = eh_proj([enorm(tok_embd) ; hnorm(h_hidden)])
//!   ... a full-attention block (identical to §2.3/§2.5) ...
//!   shared_head_norm -> `output` head
//! ```
//!
//! "Identical to §2.3/§2.5" is not a figure of speech: `blk.56` carries `attn_q` (with the gate
//! half, like the trunk's), `attn_k`, `attn_v`, `attn_q_norm`, `attn_k_norm`, `attn_output`,
//! `attn_norm`, `post_attention_norm` and `ffn_gate/up/down` — the same roles as `blk.3`, a
//! full-attention trunk block. So the draft program is *compiled by calling the same emission the
//! prefill walk uses for a non-recurrent execution*, at `t = 1`, with the `nextn.*` front end in
//! front and `nextn.shared_head_norm` + the LM head at the back. That is why this module is short,
//! and it is the reason the draft cannot drift away from the trunk's attention semantics
//! (design-plan §8: never re-derive the plan or the block structure).
//!
//! What it is *not*: a second trunk. There is no mHC (the plan says `mhc == false` for an MTP
//! execution), no GDN, and no shared KV with the trunk — the draft block attends over its own rows,
//! which is why `CacheLayout` reserves it a KV region and a **separate meta block**: one draft row
//! per speculation cycle is not one row per accepted token, and the two lengths differ by
//! construction.
//!
//! The h input (`h_hidden`) is the trunk's **normed** pre-head vector for the newest accepted
//! token: the reference's `t_h_nextn` is `build_norm(cur, output_norm)` and `graph_mtp` applies
//! `hnorm` on top of that, so the value handed over is the same vector the trunk's LM head reads
//! (see `Engine::handoff_hidden`). `hnorm` is applied here, on top of `output_norm` — not instead of it.

use sn_core::error::Result;
use sn_core::plan::Plan;

use crate::decode::{self, Bases, Builder, CacheArgs, Fusion};
use crate::prefill;

/// Where the draft program's ids/positions/meta come from in the pinned slot. The ids and positions
/// reuse the chunk arrays (one row of them: `t = 1`), the meta does not — see `mtp_meta`.
pub fn compile_mtp(
    plan: &Plan,
    slots: &decode::Slots,
    bases: Bases,
    arena_bytes: usize,
    weights: &dyn Fn(&str) -> Result<(u64, String)>,
    cache: &CacheArgs,
    il: usize,
) -> Result<crate::decode::ProgramSpec> {
    let ex = *plan.exec(il);
    if ex.mtp == 0 {
        return Err(sn_core::error::Error::msg(format!(
            "compile_mtp: execution {il} is not an MTP block (mtp == {})",
            ex.mtp
        )));
    }
    if ex.recurrent {
        return Err(sn_core::error::Error::msg("compile_mtp: the MTP block must be a full-attention block (the plan validates this, §1)"));
    }
    let hp = &plan.hp;
    let d = hp.n_embd;
    let blk = ex.tensor_block;
    let tn = |role: &str| format!("blk.{blk}.{role}");
    // `rows_gemv` with `t = 1`: every matmul goes through the row-GEMV family, which at one token is
    // the T = 1 instantiation of the same body as the decode GEMV (bit-identical by construction,
    // `gemm::rows_checks` asserts it). One matmul path for the whole Phase 9 program pair is worth
    // more than the single-row entry point, which exists only for the decode program.
    let mut b = Builder {
        ops: Vec::new(),
        inputs: Vec::new(),
        exec_ends: Vec::new(),
        cache: Some(cache),
        bases,
        slots: slots.clone(),
        fusion: Fusion::RAW,
        weights,
        n_ffn: hp.n_ffn,
        n_route: hp.dims.n_route,
        rms_eps: hp.rms_eps,
        mhc_iters: hp.mhc_iters,
        mhc_pre_scale: hp.mhc_pre_scale,
        mhc_fixed_identity: hp.mhc_fixed_identity,
        t: 1,
        rows_gemv: true,
        gdn_snap: None,
    };

    // ---- inputs ---------------------------------------------------------------------
    // The draft program reads *its own* lengths (`CacheArgs::mtp`), so the meta it stages is the
    // second block. The one token id and one position it consumes are row 0 of the chunk arrays —
    // the same pinned rows the verify program uses, which is what lets the driver stage a cycle with
    // one host write.
    let n_seq = cache.layout.geom.as_ref().map(|g| g.n_seq).unwrap_or(1);
    b.input_to("input:mtp_meta", decode::PIN_META_MTP, bases.caches + cache.layout.mtp_meta as u64, n_seq * 16);
    b.input_to("input:ids", prefill::PIN_PF_IDS, bases.activations + slots.ids as u64, 4);
    b.input_to("input:pos", prefill::PIN_PF_IDS + 4, bases.activations + slots.pos_rows as u64, 4);

    // ---- the front end: enorm(tok_embd) ; hnorm(h_hidden) -> eh_proj ------------------
    // The concatenation is an addressing fact, not a copy: each norm writes its own half of
    // `slots.concat`, in the order the reference builds it (`ggml_concat(e_norm, h_norm, 0)` in
    // `graph_mtp`), which is the order `eh_proj`'s 8192-wide input expects. Getting that backwards is
    // a plausible-looking draft with a low acceptance rate, not an error — which is why the acceptance
    // rate is one of this phase's reported numbers.
    let (emb_off, emb_ty) = weights("token_embd.weight")?;
    b.push(
        "mtp embd row",
        "input",
        gather_rows_name(&emb_ty),
        !matches!(emb_ty.as_str(), "q4_k" | "q4_ag128"),
        [((d / (crate::ops::BLOCK as usize * 16)).max(1)) as u32, 1, 1],
        crate::ops::BLOCK,
        0,
        vec![b.w_off(emb_off), b.a(slots.ids), b.a(slots.mtp_emb), i(d), l(d)],
    );
    b.push(
        "mtp enorm",
        "norm",
        "sn_rmsnorm_f32",
        false,
        [1, 1, 1],
        crate::ops::BLOCK,
        0,
        vec![b.a(slots.mtp_emb), b.w(&tn("nextn.enorm.weight"))?, b.a(slots.concat), i(d), f(hp.rms_eps), i(1)],
    );
    b.push(
        "mtp hnorm",
        "norm",
        "sn_rmsnorm_f32",
        false,
        [1, 1, 1],
        crate::ops::BLOCK,
        0,
        vec![b.a(slots.h), b.w(&tn("nextn.hnorm.weight"))?, b.a_off(slots.concat + 4 * d), i(d), f(hp.rms_eps), i(1)],
    );
    prefill::gemm(&mut b, "mtp gemv eh_proj", &tn("nextn.eh_proj.weight"), slots.concat, slots.a, 2 * d, d, 1)?;

    // ---- the block itself --------------------------------------------------------------
    // `slots.a` is the MTP block's residual stream (the mHC stream buffers are dead in a program
    // with no mHC, and reusing them keeps the arena at its Phase 7 size).
    b.rmsnorm("mtp rmsnorm attn", slots.a, &tn("attn_norm.weight"), slots.h, blk)?;
    prefill::attention_chunk(&mut b, hp, cache, il, blk, slots.h, 1)?;
    b.push(
        "mtp add residual attn",
        "add",
        "sn_add_f32",
        false,
        crate::ops::grid1d(d),
        crate::ops::BLOCK,
        0,
        vec![b.a(slots.a), b.a(slots.branch), l(d)],
    );
    b.rmsnorm("mtp rmsnorm post", slots.a, &tn("post_attention_norm.weight"), slots.h, blk)?;
    prefill::ffn_body_chunk(&mut b, blk, slots.h, 1, d)?;
    b.push(
        "mtp add residual ffn",
        "add",
        "sn_add_f32",
        false,
        crate::ops::grid1d(d),
        crate::ops::BLOCK,
        0,
        vec![b.a(slots.a), b.a(slots.branch), l(d)],
    );

    // ---- the shared head ---------------------------------------------------------------
    // `nextn.shared_head_norm` then the *trunk's* `output` matrix: the draft and the target share a
    // head, which is the whole reason a draft token is comparable to the model's own argmax.
    b.push(
        "mtp shared head norm",
        "norm",
        "sn_rmsnorm_f32",
        false,
        [1, 1, 1],
        crate::ops::BLOCK,
        0,
        vec![b.a(slots.a), b.w(&tn("nextn.shared_head_norm.weight"))?, b.a(slots.h), i(d), f(hp.rms_eps), i(1)],
    );
    prefill::gemm(&mut b, "mtp gemv output head", "output.weight", slots.h, slots.head, d, hp.vocab, 1)?;
    if bases.pinned != 0 {
        b.push(
            "mtp sample argmax",
            "sample",
            "sn_argmax_f32",
            false,
            [1, 1, 1],
            1024,
            0,
            vec![b.a(slots.head), i(hp.vocab), b.u_pin(bases.pinned + decode::PIN_SAMPLE as u64)],
        );
    }

    let nops = b.ops.len();
    Ok(crate::decode::ProgramSpec {
        ops: b.ops,
        inputs: b.inputs,
        fusion: Fusion::RAW,
        arena_bytes,
        exec_ends: vec![(il, nops)],
    })
}

fn i(v: usize) -> crate::program::Arg {
    crate::program::Arg::I32(v as i32)
}
fn l(v: usize) -> crate::program::Arg {
    crate::program::Arg::U64(v as u64)
}
fn f(v: f32) -> crate::program::Arg {
    crate::program::Arg::F32(v)
}

/// Register the GDN rollback kernel (the snapshot *write* is part of the GDN chunk kernels
/// themselves; only the rollback needs an entry point of its own).
pub const PHASE9_SPECS: &[(&str, u32)] = &[("sn_gdn_copy_f32", crate::ops::BLOCK)];

pub fn register_phase9(dev: &crate::hip::Device, reg: &mut crate::kernels::KernelRegistry) -> Result<usize> {
    let mut n = 0;
    for (name, block) in PHASE9_SPECS {
        reg.register(
            dev,
            &crate::kernels::Key { name: (*name).to_string(), shape: vec![], dtype: crate::kernels::DType::Any },
            name,
            [*block, 1, 1],
        )?;
        n += 1;
    }
    Ok(n)
}

/// The multi-row embedding gather for an embedding type that has one (AWQ phase D adds
/// `q4_ag128`; `Docs/awq-plan.md` §7). A name table rather than an inline conditional because the
/// pending-name fallback is the point: an unsupported type must say so, not launch the wrong kernel.
fn gather_rows_name(ty: &str) -> &'static str {
    match ty {
        "q4_k" => "sn_row_gather_q4_k_rows",
        "q4_ag128" => "sn_row_gather_q4_ag_rows",
        _ => "row_gather_rows",
    }
}
