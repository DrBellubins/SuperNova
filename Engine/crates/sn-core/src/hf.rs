//! The HF → engine bridge: read an AWQ safetensors checkpoint and write an engine-native image.
//!
//! This is option **S1** of `Docs/awq-plan.md` §5: convert once, then change nothing else. The
//! output is a GGUF-shaped file (readable by [`crate::gguf::Gguf`], and therefore by every gate that
//! goes through it — `sn dump --plan`, the CPU oracle, `SN_VERIFY_WEIGHTS`, `sn run`) whose matrices
//! use the private [`crate::qtypes::ty::Q4_AG128`] block, which holds an AWQ group exactly.
//!
//! Three things happen here and nothing else belongs here:
//!
//! 1. **Names** (§1.3): every engine role is built from a *weight slot* ([`Plan::weight_slot`]) and
//!    spelled through the image's [`crate::plan::SlotRule`] — GGUF parks the looped blocks at
//!    `blk.52..55`, the checkpoint stores each physical layer once under `layers.<slot>`.
//! 2. **Encoding** (§6): AWQ's `gemm` packing (n-contiguous nibbles in i32 words) is transposed into
//!    k-contiguous `q4_ag128` blocks; the embedding's `row_major` packing is reshuffled inside each
//!    row. Nothing is re-quantized, so the image's values are bit-identical to the checkpoint's.
//!    Only the MTP block, which ships unquantized, is quantized here — see §10.
//! 3. **Classification** (§4.3): every source tensor is either consumed or explicitly unused
//!    (vision, `loop_gate`, the draft block's spare norm). An unattributed source tensor is a bug
//!    in this file, not a silently wrong roofline.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::gguf::{Value, Writer};
use crate::json::Json;
use crate::plan::{Hyperparams, Plan, SlotRule};
use crate::qtypes::ty;
use crate::safetensors::Checkpoint;
use crate::dq::{Q4AG_BLOCK, Q4AG_BYTES, Q4AG_QS, Q4AG_SCALE, Q4AG_ZP};
use crate::{require, Error, Result};

/// The AWQ group size the format fixes (§1.1: `group_size: 128`, and every `k` in this model is a
/// multiple of it). `Q4AG_BLOCK` is the same number seen from the other side.
pub const AWQ_GROUP: usize = Q4AG_BLOCK;

/// What to do with the draft block, which ships BF16 (§10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpQuant {
    /// Re-encode it as `q4_ag128` (recommended: 127 MB instead of 973 MB of f32, and the draft's
    /// numbers only ever affect acceptance rate, never emitted output).
    Quantize,
    /// Widen it to f32 and keep every bit. Slow to run, exact to read.
    F32,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub mtp: MtpQuant,
    /// Worker threads for the repack. 0 = `available_parallelism()`.
    pub jobs: usize,
    pub alignment: u64,
    /// Write only the manifest and report (no data), for reading the plan of a checkpoint that has
    /// not been converted yet.
    pub dry_run: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { mtp: MtpQuant::Quantize, jobs: 0, alignment: 32, dry_run: false }
    }
}

/// One output tensor and where its bytes come from.
#[derive(Clone, Debug)]
pub struct Spec {
    /// The engine tensor name, spelled through the image's slot rule.
    pub name: String,
    /// The role (what `budget::tensor_class` will call it), for the report.
    pub role: String,
    pub ne: [u64; 4],
    pub n_dims: u32,
    pub ty: u32,
    pub job: Job,
}

/// A source tensor in AWQ's `gemm` layout: `qweight [k, n/8]` i32, `qzeros [G, n/8]` i32,
/// `scales [G, n]` f16 (§1.2a).
#[derive(Clone, Debug, Default)]
pub struct AwqGemmSrc {
    pub qweight: String,
    pub qzeros: String,
    pub scales: String,
    pub k: usize,
    pub n: usize,
    /// `row_perm[src_column] = destination row`, both counted inside this part (the caller adds the
    /// concatenation offset). Empty is the identity. It exists because the GGUF this image is
    /// compared against reads GDN V heads in *tiled* order while the checkpoint stores them grouped
    /// by K head — see [`v_head_perm`].
    pub row_perm: Vec<u32>,
    /// `kblk_perm[destination group] = source group`. Empty is the identity. Only whole 128-element
    /// groups move: the GDN V permutation is head-aligned and a head is exactly one group here
    /// (`linear_value_head_dim == AWQ_GROUP`, checked by [`v_group_perm`]).
    pub kblk_perm: Vec<u32>,
}

/// Which GDN head reorder a role's rows or columns need (`v_head_perm`). A role, not a tensor: the
/// reference converter decides it by name, and the AWQ packing must not change the answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gdn {
    None,
    /// `in_proj_qkv`: rows `[q, k, v]`, only `v` moves.
    QkvRows,
    /// `in_proj_z`: every row is a value row.
    VRows,
    /// `out_proj`: the input dimension is the value dimension.
    VCols,
    /// `in_proj_a` / `in_proj_b`: one row per value head.
    BetaRows,
}

#[derive(Clone, Debug)]
pub enum Job {
    /// Transpose one or more `gemm`-packed sources into one k-contiguous q4_ag128 matrix,
    /// concatenated along the output dimension `n` in the order given.
    AwqGemm { parts: Vec<AwqGemmSrc> },
    /// `row_major` packing (`embed_tokens` only, §1.2b): `qweight [n, k/8]`, `qzeros [n, G/8]`,
    /// `scales [n, G]`. No transpose — an in-row nibble reshuffle.
    AwqRowMajor {
        qweight: String,
        qzeros: String,
        scales: String,
        k: usize,
        n: usize,
    },
    /// Bytes through unchanged: the element type and the memory order already match. The *dims* may
    /// still be re-written (HF's `[8, 8192]` row-major is this engine's `[8192, 8]`).
    Copy { src: String, dtype: String },
    /// Widen bf16/f16/i32 to f32 element by element.
    Widen { parts: Vec<String>, dtype: String },
    /// Widen, then add 1. Every norm weight of this architecture: the checkpoint stores the
    /// un-shifted delta and the reference file (and therefore `forward.rs`'s rmsnorm) stores
    /// `1 + delta`. See [`Namer::norm`].
    WidenAdd1 { src: String, dtype: String },
    /// Widen, then negate. The `post_attention_norm` family: measured against the reference file,
    /// `image = -checkpoint` (not `+1`) — `Docs/awq-plan.md` §12F.
    WidenNegate { src: String, dtype: String },
    /// Widen, then reorder fixed-size rows of each source (and concatenate the parts). The GDN conv
    /// taps and the beta/alpha rows, which the reference file keeps in tiled V-head order.
    WidenRows { parts: Vec<String>, dtype: String, row_elems: usize, perms: Vec<Vec<u32>> },
    /// Self-quantize an unquantized source (the draft block, §10).
    Quantize { src: String, dtype: String },
    /// The GDN per-head vectors (`A_log`, `dt_bias`): widened, *transposed*, and for `A_log` also
    /// mapped to `-exp`. See [`repack_gdn_vector`].
    GdnVector {
        src: String,
        dtype: String,
        exp_negate: bool,
        groups: usize,
    },
}

#[derive(Debug, Default)]
pub struct Report {
    pub tensors: usize,
    pub stored_bytes: u64,
    pub source_tensors: usize,
    pub source_bytes: u64,
    pub unused: Vec<(String, &'static str, u64)>,
    /// Per output role: bytes written and milliseconds of repack work.
    pub per_role: Vec<(String, u64, f64)>,
    pub seconds: f64,
    pub peak_rss: u64,
    /// The largest absolute error the MTP self-quant introduced (0 when `MtpQuant::F32`).
    pub quant_worst_err: f32,
}

/// Read `config.json` (and `mtp/config.json` when the draft block is there).
pub fn read_configs(dir: &std::path::Path) -> Result<(Json, Option<Json>)> {
    let cfg = read_json(&dir.join("config.json"))?;
    let mtp = if dir.join("mtp").join("config.json").is_file() {
        Some(read_json(&dir.join("mtp/config.json"))?)
    } else {
        None
    };
    Ok((cfg, mtp))
}

fn read_json(path: &std::path::Path) -> Result<Json> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::msg(format!("open {}: {e}", path.display())))?;
    Json::parse(&text).map_err(|e| Error::msg(format!("{}: {e}", path.display())))
}

/// The full name map (§1.3): every role the plan's executions will ask for, plus the three global
/// tensors, as [`Spec`]s. `hf_prefix` is the checkpoint's own prefix for a physical layer.
pub struct Namer<'a> {
    pub plan: &'a Plan,
    /// The rule the *output image* is spelled with. The engine's own readers use `Gguf`; the HF
    /// checkpoint is read through `Physical`.
    pub out_rule: SlotRule,
    pub main: &'a Checkpoint,
    pub mtp: Option<&'a Checkpoint>,
    pub opts: Options,
}

const TRUNK_PREFIX: &str = "model.language_model.layers";

impl<'a> Namer<'a> {
    /// The HF name for a slot's base tensor, e.g. `model.language_model.layers.4.linear_attn.out_proj`.
    fn hf_base(&self, slot: usize, suffix: &str) -> String {
        format!("{TRUNK_PREFIX}.{slot}.{suffix}")
    }

    /// A bare checkpoint parameter: no `.weight` suffix, no quantized form, one name segment
    /// (`linear_attn.A_log` -> `blk.<n>.ssm_a`, `linear_attn.dt_bias` -> `blk.<n>.ssm_dt.bias`).
    /// The suffix is spelled exactly as the engine names it, because that is what `decode.rs` asks
    /// for and what `budget::audit` checks for.
    fn param(&self, ck: &Checkpoint, hf: String, suffix: &str, slot: usize) -> Result<Option<Spec>> {
        if !ck.has(&hf) {
            return Ok(None);
        }
        let info = ck.info(&hf)?;
        let ne = engine_dims(&info.shape)?;
        let n_dims = ne.iter().filter(|&&x| x != 1).count() as u32;
        let block = self.plan.block_for_slot(slot, self.out_rule)?;
        let groups = self.plan.hp.n_group;
        let job = match suffix {
            // These two are not just widened: they change order, and `A_log` changes meaning.
            "ssm_a" | "ssm_dt.bias" => Job::GdnVector {
                src: hf.clone(),
                dtype: info.dtype.clone(),
                exp_negate: suffix == "ssm_a",
                groups,
            },
            _ if info.dtype == "F32" => Job::Copy { src: hf.clone(), dtype: info.dtype.clone() },
            _ => Job::Widen { parts: vec![hf], dtype: info.dtype.clone() },
        };
        Ok(Some(Spec {
            name: format!("blk.{block}.{suffix}"),
            role: suffix.to_string(),
            ne,
            n_dims,
            ty: ty::F32,
            job,
        }))
    }

    /// An AWQ or plain weight, detected from what the checkpoint actually holds. The
    /// `modules_to_not_convert` list (`in_proj_a`, `in_proj_b`, `mhc_*`, vision) means the choice is
    /// per tensor, never per role (§4.3).
    fn weight(&self, ck: &Checkpoint, base: &str, role: &str, out_name: String) -> Result<Option<Spec>> {
        if ck.has(&format!("{base}.qweight")) {
            let (qw, qz, sc) = (
                format!("{base}.qweight"),
                format!("{base}.qzeros"),
                format!("{base}.scales"),
            );
            let (k, n) = awq_gemm_dims(ck, &qw, &sc)?;
            Ok(Some(Spec {
                name: out_name,
                role: role.to_string(),
                ne: [k as u64, n as u64, 1, 1],
                n_dims: 2,
                ty: ty::Q4_AG128,
                job: Job::AwqGemm {
                    parts: vec![AwqGemmSrc { qweight: qw, qzeros: qz, scales: sc, k, n, ..Default::default() }],
                },
            }))
        } else if ck.has(&format!("{base}.weight")) {
            let src = format!("{base}.weight");
            let info = ck.info(&src)?;
            let ne = engine_dims(&info.shape)?;
            let n_dims = ne.iter().filter(|&&x| x != 1).count() as u32;
            // f32 stays f32 with its bytes untouched; bf16/f16 are widened so every existing
            // elementwise kernel and `Mat::row_f32` keeps working (§4.3).
            let job = if info.dtype == "F32" {
                Job::Copy { src: src.clone(), dtype: info.dtype.clone() }
            } else {
                Job::Widen { parts: vec![src], dtype: info.dtype.clone() }
            };
            Ok(Some(Spec { name: out_name, role: role.to_string(), ne, n_dims, ty: ty::F32, job }))
        } else {
            Ok(None)
        }
    }

    /// Two sources concatenated along the output dimension (attn_qkv_gate = `in_proj_qkv` +
    /// `in_proj_z`; ssm_beta_alpha = `in_proj_a` + `in_proj_b`). The GGUF stores these pre-fused;
    /// the checkpoint ships them split (§1.3).
    fn weight_pair(
        &self,
        ck: &Checkpoint,
        bases: [String; 2],
        role: &str,
        out_name: String,
    ) -> Result<Option<Spec>> {
        let mut parts: Vec<AwqGemmSrc> = Vec::new();
        let mut plain: Vec<String> = Vec::new();
        let mut k = 0usize;
        let mut n = 0usize;
        let mut dtype = String::new();
        for base in bases {
            if ck.has(&format!("{base}.qweight")) {
                let (qw, qz, sc) = (
                    format!("{base}.qweight"),
                    format!("{base}.qzeros"),
                    format!("{base}.scales"),
                );
                let (kk, nn) = awq_gemm_dims(ck, &qw, &sc)?;
                if !parts.is_empty() {
                    require!(
                        kk == k,
                        Error::msg(format!("{out_name}: concat parts disagree about k ({kk} vs {k})"))
                    );
                }
                k = kk;
                n += nn;
                parts.push(AwqGemmSrc { qweight: qw, qzeros: qz, scales: sc, k: kk, n: nn, ..Default::default() });
            } else if ck.has(&format!("{base}.weight")) {
                let src = format!("{base}.weight");
                let info = ck.info(&src)?;
                require!(
                    info.shape.len() == 2,
                    Error::msg(format!("{src}: expected [out, in], got {:?}", info.shape))
                );
                let (nn, kk) = (info.shape[0] as usize, info.shape[1] as usize);
                if !plain.is_empty() {
                    require!(
                        kk == k && info.dtype == dtype,
                        Error::msg(format!("{out_name}: concat parts disagree about k or dtype"))
                    );
                }
                k = kk;
                n += nn;
                dtype = info.dtype.clone();
                plain.push(src);
            } else {
                return Ok(None);
            }
        }
        require!(
            parts.len() + plain.len() == 2,
            Error::msg(format!("{out_name}: a mixed quantized/unquantized pair is not supported"))
        );
        if !parts.is_empty() {
            Ok(Some(Spec {
                name: out_name,
                role: role.to_string(),
                ne: [k as u64, n as u64, 1, 1],
                n_dims: 2,
                ty: ty::Q4_AG128,
                job: Job::AwqGemm { parts },
            }))
        } else {
            Ok(Some(Spec {
                name: out_name,
                role: role.to_string(),
                ne: [k as u64, n as u64, 1, 1],
                n_dims: 2,
                ty: ty::F32,
                job: Job::Widen { parts: plain, dtype },
            }))
        }
    }

    /// A norm weight, in the convention this engine and the reference file use.
    ///
    /// The checkpoint stores the *delta* around 1 and the GGUF stores `1 + delta`: the fork's
    /// converter writes `data_torch + 1` for every `*norm.weight` except
    /// `linear_attn.norm.weight` (`conversion/qwen.py`, in `modify_tensors`, just above the GDN
    /// reorders). Measured on the two files: `blk.3.attn_q_norm.weight` is exactly `hf + 1`, and
    /// `blk.1.ssm_norm.weight` — the one the rule excludes — is exactly `hf`. Getting this wrong is
    /// not a rounding difference: every rmsnorm in the model is off by one, and the model emits
    /// uniform garbage (`Docs/awq-plan.md` §12E).
    fn norm(&self, ck: &Checkpoint, base: String, role: &str, out_name: String) -> Result<Option<Spec>> {
        // A base name, not a source name: like `weight`, this reads `<base>.weight`.
        let hf = format!("{base}.weight");
        if !ck.has(&hf) {
            return Ok(None);
        }
        let info = ck.info(&hf)?;
        let ne = engine_dims(&info.shape)?;
        let n_dims = ne.iter().filter(|&&x| x != 1).count() as u32;
        Ok(Some(Spec {
            name: out_name,
            role: role.to_string(),
            ne,
            n_dims,
            ty: ty::F32,
            job: norm_job(&hf, &info.dtype, role),
        }))
    }

    /// The four GDN roles whose rows or columns the reference converter reorders into tiled V-head
    /// order (`v_head_perm`). Applied on top of [`Self::weight`]/[`Self::weight_pair`], which have
    /// already decided the element type: the reorder is a property of the *role*, not of the packing.
    fn gdn(&self, spec: Option<Spec>, what: Gdn) -> Option<Spec> {
        let mut s = spec?;
        let hp = &self.plan.hp.dims;
        match (&mut s.job, what) {
            // in_proj_qkv: rows [q, k, v] with only v moved; in_proj_z: every row is v.
            (Job::AwqGemm { parts }, Gdn::QkvRows) if parts.len() == 2 => {
                parts[0].row_perm = self.v_row_perm(2 * hp.n_k_heads * hp.d_k);
                parts[1].row_perm = self.v_row_perm(0);
            }
            (Job::AwqGemm { parts }, Gdn::VRows) => {
                for p in parts.iter_mut() {
                    p.row_perm = self.v_row_perm(0);
                }
            }
            (Job::AwqGemm { parts }, Gdn::VCols) => {
                for p in parts.iter_mut() {
                    p.kblk_perm = v_group_perm(hp);
                }
            }
            // in_proj_a / in_proj_b: one row per value head. Each row is the whole input dimension,
            // because the role is a matmul and `weight` already decided the memory order is k-major.
            (Job::Widen { parts, dtype }, Gdn::BetaRows) => {
                let perm = v_head_perm(hp, 1);
                s.job = Job::WidenRows {
                    parts: parts.clone(),
                    dtype: dtype.clone(),
                    row_elems: self.plan.hp.n_embd,
                    perms: parts.iter().map(|_| perm.clone()).collect(),
                };
            }
            (Job::AwqGemm { parts }, Gdn::BetaRows) => {
                for p in parts.iter_mut() {
                    p.row_perm = invert(&v_head_perm(hp, 1));
                }
            }
            _ => {}
        }
        Some(s)
    }

    /// `v_head_perm` in the direction the AWQ repack writes with, prefixed by the identity for the
    /// q/k rows of `in_proj_qkv`.
    fn v_row_perm(&self, prefix: usize) -> Vec<u32> {
        v_row_perm(&self.plan.hp.dims, prefix)
    }

    /// The conv taps: `[d_qk + d_inner, d_conv]` channels, of which only the value channels move.
    fn gdn_conv(&self, spec: Option<Spec>) -> Option<Spec> {
        let mut s = spec?;
        if let Job::Widen { parts, dtype } = &s.job {
            let prefix = 2 * self.plan.hp.dims.n_k_heads * self.plan.hp.dims.d_k;
            // Absolute row indices: `v_head_perm` counts inside the value region, the conv table
            // counts over the whole [q, k, v] channel axis.
            let mut perm: Vec<u32> = (0..prefix as u32).collect();
            perm.extend(v_head_perm(&self.plan.hp.dims, self.plan.hp.dims.d_v).iter().map(|p| p + prefix as u32));
            s.job = Job::WidenRows {
                parts: parts.clone(),
                dtype: dtype.clone(),
                row_elems: self.plan.hp.d_conv,
                perms: vec![perm],
            };
        }
        Some(s)
    }

    /// Every tensor for one physical block, in the order the plan will ask for them.
    fn add_block(&self, specs: &mut Vec<Spec>, slot: usize, recurrent: bool, mhc: bool) -> Result<()> {
        let out = |role: &str, kind: &str| -> String {
            // The slot comes from `weight_slots()`, so `block_for_slot` cannot fail here; if it ever
            // does, that is an internal contradiction between the plan and this file.
            self.plan
                .tensor_name_for_slot(slot, self.out_rule, role, kind)
                .unwrap_or_else(|e| panic!("hf::add_block: slot {slot}: {e}"))
        };
        macro_rules! add {
            ($e:expr) => {
                if let Some(s) = $e {
                    specs.push(s);
                }
            };
        }

        add!(self.norm(self.main, self.hf_base(slot, "input_layernorm"), "attn_norm", out("attn_norm", "weight"))?);
        add!(self.norm(
            self.main,
            self.hf_base(slot, "post_attention_layernorm"),
            "post_attention_norm",
            out("post_attention_norm", "weight"),
        )?);

        if recurrent {
            add!(self.gdn(
                self.weight_pair(
                    self.main,
                    [self.hf_base(slot, "linear_attn.in_proj_qkv"), self.hf_base(slot, "linear_attn.in_proj_z")],
                    "attn_qkv_gate",
                    out("attn_qkv_gate", "weight"),
                )?,
                Gdn::QkvRows,
            ));
            add!(self.gdn(
                self.weight(self.main, &self.hf_base(slot, "linear_attn.out_proj"), "ssm_out", out("ssm_out", "weight"))?,
                Gdn::VCols,
            ));
            add!(self.gdn(
                self.weight_pair(
                    self.main,
                    [self.hf_base(slot, "linear_attn.in_proj_a"), self.hf_base(slot, "linear_attn.in_proj_b")],
                    "ssm_beta_alpha",
                    out("ssm_beta_alpha", "weight"),
                )?,
                Gdn::BetaRows,
            ));
            // conv1d: HF `[d_inner, 1, d_conv]`, engine `[d_conv, d_inner]` — the same memory order
            // *except* for the value channels, which the reference file keeps in tiled V-head order
            // (§1.3, and `gdn_conv`).
            add!(self.gdn_conv(
                self.weight(self.main, &self.hf_base(slot, "linear_attn.conv1d"), "ssm_conv1d", out("ssm_conv1d", "weight"))?,
            ));
            add!(self.weight(self.main, &self.hf_base(slot, "linear_attn.norm"), "ssm_norm", out("ssm_norm", "weight"))?);
            add!(self.param(self.main, self.hf_base(slot, "linear_attn.A_log"), "ssm_a", slot)?);
            add!(self.param(self.main, self.hf_base(slot, "linear_attn.dt_bias"), "ssm_dt.bias", slot)?);
        } else {
            for (role, suffix) in [
                ("attn_q", "self_attn.q_proj"),
                ("attn_k", "self_attn.k_proj"),
                ("attn_v", "self_attn.v_proj"),
                ("attn_output", "self_attn.o_proj"),
            ] {
                add!(self.weight(self.main, &self.hf_base(slot, suffix), role, out(role, "weight"))?);
            }
            for (role, suffix) in [("attn_q_norm", "self_attn.q_norm"), ("attn_k_norm", "self_attn.k_norm")] {
                add!(self.norm(self.main, self.hf_base(slot, suffix), role, out(role, "weight"))?);
            }
        }

        if mhc {
            // HF row-major [n_route, hc_width] *is* this engine's [hc_width, n_route]: the last
            // dimension is contiguous in both, so the bytes go through untouched (§1.3).
            for (role, suffix) in [("hc_attn_fn", "mhc_attn"), ("hc_ffn_fn", "mhc_ffn")] {
                add!(self.weight(self.main, &self.hf_base(slot, suffix), role, out(role, "weight"))?);
                let b = self.hf_base(slot, suffix);
                if self.main.has(&format!("{b}.bias")) {
                    let src = format!("{b}.bias");
                    let info = self.main.info(&src)?;
                    let ne = engine_dims(&info.shape)?;
                    let job = if info.dtype == "F32" {
                        Job::Copy { src: src.clone(), dtype: info.dtype.clone() }
                    } else {
                        Job::Widen { parts: vec![src], dtype: info.dtype.clone() }
                    };
                    specs.push(Spec {
                        name: out(role, "bias"),
                        role: format!("{role}.bias"),
                        ne,
                        n_dims: 1,
                        ty: ty::F32,
                        job,
                    });
                }
            }
        }

        for (role, suffix) in [
            ("ffn_gate", "mlp.gate_proj"),
            ("ffn_up", "mlp.up_proj"),
            ("ffn_down", "mlp.down_proj"),
        ] {
            add!(self.weight(self.main, &self.hf_base(slot, suffix), role, out(role, "weight"))?);
        }
        Ok(())
    }

    /// The draft block: one full-attention block plus the `nextn.*` front end, from the separate
    /// `mtp/` checkpoint (§10).
    fn add_mtp(&self, specs: &mut Vec<Spec>, slot: usize) -> Result<()> {
        let ck = match self.mtp {
            Some(c) => c,
            None => return Ok(()),
        };
        let out = |role: &str, kind: &str| -> String {
            // The slot comes from `weight_slots()`, so `block_for_slot` cannot fail here; if it ever
            // does, that is an internal contradiction between the plan and this file.
            self.plan
                .tensor_name_for_slot(slot, self.out_rule, role, kind)
                .unwrap_or_else(|e| panic!("hf::add_mtp: slot {slot}: {e}"))
        };
        let mut plain = |role: &str, kind: &str, hf: &str| -> Result<()> {
            let src = format!("mtp.{hf}");
            require!(
                ck.has(&src),
                Error::msg(format!("draft block: mtp checkpoint has no {src} (needed for {role})"))
            );
            let info = ck.info(&src)?;
            let ne = engine_dims(&info.shape)?;
            let n_dims = ne.iter().filter(|&&x| x != 1).count() as u32;
            let quant = self.opts.mtp == MtpQuant::Quantize && n_dims == 2;
            specs.push(Spec {
                name: out(role, kind),
                role: role.to_string(),
                ne,
                n_dims,
                ty: if quant { ty::Q4_AG128 } else { ty::F32 },
                job: if quant {
                    Job::Quantize { src, dtype: info.dtype.clone() }
                } else if role.ends_with("norm") {
                    // The draft block's norms follow the trunk's convention, per family, and the draft
                    // path reads them the same way (`norm_job`).
                    norm_job(&src, &info.dtype, role)
                } else {
                    Job::Widen { parts: vec![src], dtype: info.dtype.clone() }
                },
            });
            Ok(())
        };
        plain("attn_norm", "weight", "layers.0.input_layernorm.weight")?;
        plain("post_attention_norm", "weight", "layers.0.post_attention_layernorm.weight")?;
        for (role, suffix) in [
            ("attn_q", "layers.0.self_attn.q_proj.weight"),
            ("attn_k", "layers.0.self_attn.k_proj.weight"),
            ("attn_v", "layers.0.self_attn.v_proj.weight"),
            ("attn_output", "layers.0.self_attn.o_proj.weight"),
            ("attn_q_norm", "layers.0.self_attn.q_norm.weight"),
            ("attn_k_norm", "layers.0.self_attn.k_norm.weight"),
        ] {
            plain(role, "weight", suffix)?;
        }
        for (role, suffix) in [
            ("ffn_gate", "layers.0.mlp.gate_proj.weight"),
            ("ffn_up", "layers.0.mlp.up_proj.weight"),
            ("ffn_down", "layers.0.mlp.down_proj.weight"),
        ] {
            plain(role, "weight", suffix)?;
        }
        plain("nextn.eh_proj", "weight", "fc.weight")?;
        for (role, suffix) in [
            ("nextn.enorm", "pre_fc_norm_embedding.weight"),
            ("nextn.hnorm", "pre_fc_norm_hidden.weight"),
            ("nextn.shared_head_norm", "main_norm.weight"),
        ] {
            plain(role, "weight", suffix)?;
        }
        Ok(())
    }

    /// The manifest: every tensor the plan will ask for, in a deterministic order (global tensors,
    /// then blocks by ascending slot, then the draft block).
    pub fn manifest(&self) -> Result<Vec<Spec>> {
        let hp = &self.plan.hp;
        let mut specs: Vec<Spec> = Vec::new();

        // --- global tensors ------------------------------------------------------------------
        // The embedding is the only `row_major` AWQ tensor (`quantization_config.embedding`).
        let emb = "model.language_model.embed_tokens";
        require!(
            self.main.has(&format!("{emb}.qweight")),
            Error::msg("no model.language_model.embed_tokens.qweight in the checkpoint")
        );
        {
            let q = self.main.info(&format!("{emb}.qweight"))?;
            let s = self.main.info(&format!("{emb}.scales"))?;
            require!(
                q.shape.len() == 2 && q.shape[1] * 8 == hp.n_embd as u64,
                Error::msg(format!(
                    "embed_tokens.qweight shape {:?} is not row-major for n_embd {}",
                    q.shape, hp.n_embd
                ))
            );
            let (n, g) = (s.shape[0] as usize, s.shape[1] as usize);
            require!(
                g * AWQ_GROUP == hp.n_embd && n == hp.vocab,
                Error::msg(format!(
                    "embed_tokens.scales shape {:?} disagrees with vocab {} / n_embd {}",
                    s.shape, hp.vocab, hp.n_embd
                ))
            );
            specs.push(Spec {
                name: self.plan.token_embd(),
                role: "token_embd.weight".into(),
                ne: [hp.n_embd as u64, hp.vocab as u64, 1, 1],
                n_dims: 2,
                ty: ty::Q4_AG128,
                job: Job::AwqRowMajor {
                    qweight: format!("{emb}.qweight"),
                    qzeros: format!("{emb}.qzeros"),
                    scales: format!("{emb}.scales"),
                    k: hp.n_embd,
                    n,
                },
            });
        }
        {
            let head = awq_gemm_dims(self.main, "lm_head.qweight", "lm_head.scales")?;
            require!(
                head.1 == hp.vocab && head.0 == hp.n_embd,
                Error::msg(format!(
                    "lm_head is {}x{}, expected {}x{}",
                    head.1, head.0, hp.vocab, hp.n_embd
                ))
            );
            specs.push(Spec {
                name: self.plan.output(),
                role: "output.weight".into(),
                ne: [head.0 as u64, head.1 as u64, 1, 1],
                n_dims: 2,
                ty: ty::Q4_AG128,
                job: Job::AwqGemm {
                    parts: vec![AwqGemmSrc {
                        qweight: "lm_head.qweight".into(),
                        qzeros: "lm_head.qzeros".into(),
                        scales: "lm_head.scales".into(),
                        k: head.0,
                        n: head.1,
                        ..Default::default()
                    }],
                },
            });
        }
        {
            let (name, hf) = ("output_norm.weight", "model.language_model.norm.weight");
            let info = self.main.info(hf)?;
            let ne = engine_dims(&info.shape)?;
            let n_dims = ne.iter().filter(|&&x| x != 1).count() as u32;
            specs.push(Spec {
                name: name.into(),
                role: name.into(),
                ne,
                n_dims,
                ty: ty::F32,
                job: norm_job(hf, &info.dtype, name),
            });
        }

        // --- blocks --------------------------------------------------------------------------
        // Which physical block is recurrent/mHC comes from the *plan*, not from a guess: the first
        // visit of each slot decides, exactly as the forward decides.
        let mut recurrent = vec![false; self.plan.n_physical];
        let mut mhc = vec![false; self.plan.n_physical];
        for e in &self.plan.execs {
            if !recurrent[e.physical] {
                recurrent[e.physical] = e.recurrent;
                mhc[e.physical] = e.mhc;
            }
        }
        for slot in self.plan.weight_slots() {
            let e = self.plan.execs.iter().find(|x| x.physical == slot).unwrap();
            if e.mtp != 0 {
                self.add_mtp(&mut specs, slot)?;
            } else {
                self.add_block(&mut specs, slot, recurrent[slot], mhc[slot])?;
            }
        }
        Ok(specs)
    }
}

/// `[out, in]` (torch) -> `[in, out]` (this engine); 1s dropped, since `ne` is the *shape that
/// matters to the kernels* and `ne[0]` is the contiguous extent.
fn engine_dims(shape: &[u64]) -> Result<[u64; 4]> {
    let mut ne = [1u64; 4];
    let mut i = 0;
    for &d in shape.iter().rev() {
        if d == 1 {
            continue;
        }
        require!(
            i < 4,
            Error::msg(format!("shape {shape:?} has more than four non-singleton dimensions"))
        );
        ne[i] = d;
        i += 1;
    }
    Ok(ne)
}

/// `qweight [k, n/8]` + `scales [G, n]` -> `(k, n)`, with the group size cross-checked.
fn awq_gemm_dims(ck: &Checkpoint, qw: &str, sc: &str) -> Result<(usize, usize)> {
    let a = ck.info(qw)?;
    let b = ck.info(sc)?;
    require!(
        a.shape.len() == 2 && a.shape[1] * 8 >= 8,
        Error::msg(format!("{qw}: expected shape [k, n/8], got {:?}", a.shape))
    );
    require!(
        b.shape.len() == 2,
        Error::msg(format!("{sc}: expected shape [G, n], got {:?}", b.shape))
    );
    let (k, n) = (a.shape[0] as usize, b.shape[1] as usize);
    require!(
        a.shape[1] * 8 == n as u64,
        Error::msg(format!("{qw}: {} words is not n/8 for n = {n}", a.shape[1]))
    );
    require!(
        b.shape[0] as usize * AWQ_GROUP == k,
        Error::msg(format!("{sc}: {} groups is not k/{AWQ_GROUP} for k = {k}", b.shape[0]))
    );
    require!(
        a.dtype == "I32",
        Error::msg(format!("{qw}: expected I32 nibble words, got {}", a.dtype))
    );
    require!(
        b.dtype == "F16",
        Error::msg(format!("{sc}: expected F16 scales, got {}", b.dtype))
    );
    Ok((k, n))
}

// ---------------------------------------------------------------------------------------------
// The repacks.

/// One `gemm`-packed source row group written into a k-contiguous output.
///
/// Loop order matters here and is not incidental: for a fixed *octet of output columns* the source
/// words are contiguous along `k` (one i32 holds the eight nibbles of columns `j0..j0+7`), and the
/// eight output rows each receive 64 contiguous bytes per group. Any other order pays a strided read
/// or a strided write per weight instead of per octet.
fn repack_awq_gemm(part: &AwqGemmSrc, src: &[u8], qz: &[u8], sc: &[u8], dst: &mut [u8], n_off: usize) {
    let (k, n) = (part.k, part.n);
    let groups = k / AWQ_GROUP;
    let src_words = n / 8; // i32 words per source row
    debug_assert_eq!(src.len(), k * src_words * 4);
    debug_assert_eq!(qz.len(), groups * src_words * 4);
    debug_assert_eq!(sc.len(), groups * n * 2);
    let dst_row = |src_col: usize| -> usize {
        if part.row_perm.is_empty() {
            src_col
        } else {
            part.row_perm[src_col] as usize
        }
    };
    for gi in 0..groups {
        // Which *source* group supplies this destination group (a whole-group move, see the field
        // comment on `AwqGemmSrc`).
        let sg = if part.kblk_perm.is_empty() { gi } else { part.kblk_perm[gi] as usize };
        for jj in 0..src_words {
            let q0 = jj * 8; // first of the eight output columns this word covers
            for ki in 0..AWQ_GROUP {
                let word = u32::from_le_bytes([
                    src[((sg * AWQ_GROUP + ki) * src_words + jj) * 4],
                    src[((sg * AWQ_GROUP + ki) * src_words + jj) * 4 + 1],
                    src[((sg * AWQ_GROUP + ki) * src_words + jj) * 4 + 2],
                    src[((sg * AWQ_GROUP + ki) * src_words + jj) * 4 + 3],
                ]);
                let kk = gi * AWQ_GROUP + ki;
                let byte = (kk % AWQ_GROUP) / 2;
                let shift = 4 * (kk % 2);
                for c in 0..8 {
                    let nib = (word >> (4 * c)) & 0xF;
                    let j = n_off + dst_row(q0 + c);
                    let row = j * (groups * Q4AG_BYTES);
                    dst[row + gi * Q4AG_BYTES + Q4AG_QS + byte] &= !(0xFu8 << shift);
                    dst[row + gi * Q4AG_BYTES + Q4AG_QS + byte] |= (nib as u8) << shift;
                }
            }
        }
        // The per-group scale and zero point, once per output column.
        for jj in 0..src_words {
            let zword = u32::from_le_bytes([
                qz[(sg * src_words + jj) * 4],
                qz[(gi * src_words + jj) * 4 + 1],
                qz[(gi * src_words + jj) * 4 + 2],
                qz[(gi * src_words + jj) * 4 + 3],
            ]);
            for c in 0..8 {
                let jc = jj * 8 + c;
                let row = (n_off + dst_row(jc)) * (groups * Q4AG_BYTES);
                let b = row + gi * Q4AG_BYTES;
                let sh = u16::from_le_bytes([
                    sc[(sg * n + jc) * 2],
                    sc[(gi * n + jc) * 2 + 1],
                ]);
                dst[b + Q4AG_SCALE] = (sh & 0xFF) as u8;
                dst[b + Q4AG_SCALE + 1] = (sh >> 8) as u8;
                dst[b + Q4AG_ZP] = ((zword >> (4 * c)) & 0xF) as u8;
            }
        }
    }
}

/// `row_major` (embedding): one source *row* per output row, no transpose (§1.2b).
///
/// The nibbles need no work at all: an AWQ i32 word holds eight consecutive elements, low nibble
/// first, and a `q4_ag128` block holds 128 consecutive elements two per byte — so the source row's
/// 64 bytes per group are the destination block's 64 bytes, byte for byte. Only the scales and zero
/// points move.
fn repack_awq_rowmajor(k: usize, n: usize, qw: &[u8], qz: &[u8], sc: &[u8], dst: &mut [u8]) {
    let groups = k / AWQ_GROUP;
    let src_words = k / 8; // i32 words per source row
    debug_assert_eq!(qw.len(), n * src_words * 4);
    debug_assert_eq!(qz.len(), n * groups.div_ceil(8) * 4);
    debug_assert_eq!(sc.len(), n * groups * 2);
    for j in 0..n {
        let dstrow = j * (groups * Q4AG_BYTES);
        for gi in 0..groups {
            let sidx = (j * src_words + gi * (AWQ_GROUP / 8)) * 4;
            let didx = dstrow + gi * Q4AG_BYTES + Q4AG_QS;
            dst[didx..didx + 64].copy_from_slice(&qw[sidx..sidx + 64]);
            // One zero point per (row, group), eight to an i32 word; one f16 scale per (row, group).
            let zword = u32::from_le_bytes([
                qz[(j * groups.div_ceil(8) + gi / 8) * 4],
                qz[(j * groups.div_ceil(8) + gi / 8) * 4 + 1],
                qz[(j * groups.div_ceil(8) + gi / 8) * 4 + 2],
                qz[(j * groups.div_ceil(8) + gi / 8) * 4 + 3],
            ]);
            let sh = u16::from_le_bytes([sc[(j * groups + gi) * 2], sc[(j * groups + gi) * 2 + 1]]);
            let b = dstrow + gi * Q4AG_BYTES;
            dst[b + Q4AG_SCALE] = (sh & 0xFF) as u8;
            dst[b + Q4AG_SCALE + 1] = (sh >> 8) as u8;
            dst[b + Q4AG_ZP] = ((zword >> (4 * (gi % 8))) & 0xF) as u8;
        }
    }
}

/// bf16 / f16 / f32 source bytes to f32 bytes, concatenated over `parts`.
/// The GDN per-head vectors, in the two conventions this engine reads them in.
///
/// **Order.** The checkpoint stores `A_log` and `dt_bias` group-major, `[n_groups,
/// heads_per_group]`; `forward.rs` indexes them by head, so the reference GGUF holds the transpose,
/// `[heads_per_group, n_groups]`. Measured against the reference file on blocks 0, 1, 2 and 4 and on
/// both vectors — the same permutation every time:
///
/// ```text
/// engine[i] = checkpoint[(i % groups) * (n / groups) + i / groups]
/// ```
///
/// **Meaning.** `A_log` is a log; `forward.rs` documents `ssm_a` as stored `-exp(A_log)`, and that
/// is what the reference file contains (verified: `-exp(-2.656) = -0.0702` at index 0 of block 0).
/// Doing both here keeps the forward reading one convention whatever the source file was.
fn repack_gdn_vector(dtype: &str, src: &[u8], exp_negate: bool, groups: usize, dst: &mut [u8]) -> Result<()> {
    let n = decode_count(dtype, src.len());
    require!(
        groups >= 1 && n % groups == 0,
        Error::msg(format!(
            "GDN vector of {n} values cannot be re-ordered around {} groups",
            groups
        ))
    );
    let per = n / groups;
    let mut flat = vec![0u8; n * 4];
    widen_into(dtype, src, &mut flat);
    for i in 0..n {
        let j = (i % groups) * per + i / groups;
        let mut v = f32::from_le_bytes(flat[j * 4..][..4].try_into().unwrap());
        if exp_negate {
            v = -((v as f64).exp() as f32);
        }
        dst[i * 4..][..4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

fn repack_widen(dtype: &str, parts: &[&[u8]], dst: &mut [u8]) -> Result<()> {
    let mut o = 0usize;
    for p in parts {
        widen_into(dtype, p, &mut dst[o * 4..]);
        o += decode_count(dtype, p.len());
    }
    require!(
        o * 4 == dst.len(),
        Error::msg(format!("repack_widen: {dtype} produced {o} elements into a {}-byte destination", dst.len()))
    );
    Ok(())
}

/// Widen, then add 1: the norm convention of this architecture. `repack_widen` has already written
/// f32, so this is an in-place pass over the destination.
/// The norm convention, by role. Two families, both measured against the reference file rather than
/// assumed (`Docs/awq-plan.md` §12F): the trunk/head norm weights are stored shifted (`image =
/// checkpoint + 1`, exact for `attn_q_norm`, exact-ish for `attn_norm`/`output_norm` where the AWQ
/// export has not folded a factor into them), and `post_attention_norm` is stored **negated**
/// (`image = -checkpoint`, exact to 0.4 % at two layers). A checkpoint whose branch weights carry AWQ
/// scale factors is self-consistent only if the matching norm is read the same way, so this table is
/// part of the numeric contract, not a detail.
fn norm_job(src: &str, dtype: &str, role: &str) -> Job {
    // Default: **verbatim**. A checkpoint-native bridge follows the conventions of the runtime that
    // ships with the checkpoint, and LightLLM's `sensenova_loop` (the reference runtime for this AWQ
    // release) loads norm weights with a bare `copy_` and multiplies by them in `mhc/pre_norm.py` —
    // no shift, no sign flip. `SN_NORM_RULE=gguf` selects the llama.cpp converter's per-family
    // conventions instead (`+1`, and negate for `post_attention_norm`), which is what an image built
    // to *compare against* a reference GGUF wants; measured, both are catastrophic against that file
    // (2.41e6 vs 7.04e5 perplexity — verbatim is the less wrong), see Docs/awq-plan.md §12F.
    match std::env::var("SN_NORM_RULE").as_deref() {
        Ok("gguf") | Ok("plus1") => {}
        _ => return Job::Widen { parts: vec![src.to_string()], dtype: dtype.to_string() },
    }
    if role.contains("post_attention") {
        Job::WidenNegate { src: src.to_string(), dtype: dtype.to_string() }
    } else {
        Job::WidenAdd1 { src: src.to_string(), dtype: dtype.to_string() }
    }
}

fn repack_widen_add1(dtype: &str, parts: &[&[u8]], dst: &mut [u8]) -> Result<()> {
    repack_widen(dtype, parts, dst)?;
    for w in dst.chunks_exact_mut(4) {
        w.copy_from_slice(&(f32::from_le_bytes([w[0], w[1], w[2], w[3]]) + 1.0).to_le_bytes());
    }
    Ok(())
}

/// Widen each part, then reorder its rows of `row_elems` elements, and concatenate. Used for the
/// GDN conv taps (a channel permutation) and the beta/alpha rows (one element each).
fn repack_widen_rows(dtype: &str, parts: &[&[u8]], row: usize, perms: &[&[u32]], dst: &mut [u8]) -> Result<()> {
    let mut o = 0usize; // f32 elements written
    for (p, perm) in parts.iter().zip(perms.iter()) {
        let esz = crate::safetensors::elem_size(dtype).unwrap_or(4);
        let rows = p.len() / esz / row;
        require!(
            perm.is_empty() || perm.len() == rows,
            Error::msg(format!("repack_widen_rows: a {rows}-row permutation of length {}", perm.len()))
        );
        let mut tmp = vec![0u8; row * esz];
        for r in 0..rows {
            let src = if perm.is_empty() { r } else { perm[r] as usize };
            tmp.copy_from_slice(&p[src * row * esz..(src + 1) * row * esz]);
            widen_into(dtype, &tmp, &mut dst[(o + r * row) * 4..]);
        }
        o += rows * row;
    }
    require!(
        o * 4 == dst.len(),
        Error::msg(format!("repack_widen_rows: produced {o} elements into a {}-byte destination", dst.len()))
    );
    Ok(())
}

/// The inverse of a permutation, for the tables `repack_awq_gemm` (source -> destination) needs.
fn invert(p: &[u32]) -> Vec<u32> {
    let mut inv = vec![0u32; p.len()];
    for (d, s) in p.iter().enumerate() {
        inv[*s as usize] = d as u32;
    }
    inv
}

/// The GDN V-head reorder the reference converter applies (`conversion/qwen.py::_reorder_v_heads`):
/// the checkpoint stores value heads **grouped by key head** — `(key_head, value_head_within_key,
/// channel)` — and the GGUF (and this engine) reads them **tiled** — `(value_head_within_key,
/// key_head, channel)`. Returns a `perm[destination] = source` table over `n_v_heads * head` rows;
/// with `head = 1` it is the same permutation over the heads themselves (A_log, dt_bias, beta/alpha).
fn v_head_perm(hp: &crate::plan::Dims, head: usize) -> Vec<u32> {
    let (nk, nv) = (hp.n_k_heads, hp.n_v_heads);
    let per = nv / nk.max(1);
    let mut p = vec![0u32; nv * head];
    for g in 0..nk {
        for i in 0..per {
            for d in 0..head {
                p[(i * nk + g) * head + d] = ((g * per + i) * head + d) as u32;
            }
        }
    }
    p
}

/// `v_head_perm` lifted from heads-of-`AWQ_GROUP` weights to AWQ *groups*: valid exactly when a
/// value head is one group wide, which is what `linear_value_head_dim == 128` means here.
fn v_group_perm(hp: &crate::plan::Dims) -> Vec<u32> {
    assert_eq!(
        hp.d_v, AWQ_GROUP,
        "the out_proj k-axis permutation needs value heads to be one AWQ group wide"
    );
    v_head_perm(hp, 1)
}

/// The identity for the key/query part of a GDN row axis, followed by the V reorder: the row axis of
/// `in_proj_qkv` is `[q, k, v]` and only `v` moves (`conversion/qwen.py`, same function).
fn v_row_perm(hp: &crate::plan::Dims, prefix: usize) -> Vec<u32> {
    let v = v_head_perm(hp, hp.d_v);
    // Invert to `perm[source] = destination`, the direction `repack_awq_gemm` writes with.
    let mut inv = vec![0u32; v.len()];
    for (d, s) in v.iter().enumerate() {
        inv[*s as usize] = (prefix + d) as u32;
    }
    let mut p: Vec<u32> = (0..prefix as u32).collect();
    p.extend(inv);
    p
}

fn decode_count(dtype: &str, bytes: usize) -> usize {
    bytes / crate::safetensors::elem_size(dtype).unwrap_or(4)
}

/// Widen a run of stored scalars into f32 bytes, one element at a time.
///
/// `NaN`/inf pass through unchanged: these are norms, biases and conv taps, and a widening that
/// quietly mapped NaN to 0 would hide a bad checkpoint.
fn widen_into(dtype: &str, b: &[u8], dst: &mut [u8]) {
    let esz = crate::safetensors::elem_size(dtype).unwrap_or(4);
    for (i, c) in b.chunks_exact(esz).enumerate() {
        let v = match dtype {
            "F32" => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            "BF16" => f32::from_bits(u32::from_le_bytes([0, 0, c[0], c[1]])),
            "F16" => crate::dq::f16_to_f32(u16::from_le_bytes([c[0], c[1]])),
            "I32" => i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32,
            "U8" => c[0] as f32,
            "I8" => c[0] as i8 as f32,
            "I16" => i16::from_le_bytes([c[0], c[1]]) as f32,
            "F64" => f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32,
            _ => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
        };
        dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Self-quantize (the draft block, awq-plan §10): widen into a scratch row at a time, then encode
/// each 128-element block. Streaming keeps host memory at one block, which matters: the draft block
/// is 243 million weights.
fn repack_quantize(dtype: &str, src: &[u8], dst: &mut [u8]) -> f32 {
    let esz = crate::safetensors::elem_size(dtype).unwrap_or(4);
    let mut worst = 0f32;
    let mut row = [0f32; Q4AG_BLOCK];
    for (b, chunk) in src.chunks_exact(esz * Q4AG_BLOCK).enumerate() {
        let mut out = [0u8; Q4AG_BYTES];
        for (i, c) in chunk.chunks_exact(esz).enumerate() {
            let mut tmp = [0u8; 4];
            widen_into(dtype, c, &mut tmp);
            row[i] = f32::from_le_bytes(tmp);
        }
        let e = crate::dq::q4ag_encode(&row, &mut out);
        dst[b * Q4AG_BYTES..b * Q4AG_BYTES + Q4AG_BYTES].copy_from_slice(&out);
        if e > worst {
            worst = e;
        }
    }
    worst
}

// ---------------------------------------------------------------------------------------------
// The image.

/// Write every metadata pair the engine's `Hyperparams::from_gguf` reads, derived from the
/// [`Hyperparams`] this bridge already computed. Writing them back out is what makes option S1 work:
/// the image then carries the same plan, in the same spelling, as the GGUF (`Docs/awq-plan.md` §5).
pub fn write_meta(w: &mut Writer, hp: &Hyperparams, tok: &TokenTables) -> Result<()> {
    let p = "sensenova_loop.";
    w.kv("general.architecture", Value::Str(hp.arch.clone()));
    w.kv("general.name", Value::Str(format!("{} (AWQ)", hp.name)));
    w.kv("general.type", Value::Str("model".into()));
    w.kv("general.file_type", Value::U32(255)); // -> "AWQ-4B g128 (zp)"
    w.kv("general.quantization_version", Value::U32(2));
    w.kv(
        "general.quantization.description",
        Value::Str(format!("{} -> q4_ag128 (128-element blocks, unsigned zero points)", hp.quant_label)),
    );

    w.kv(&format!("{p}block_count"), Value::U32(hp.n_layer_all as u32));
    w.kv(&format!("{p}nextn_predict_layers"), Value::U32(hp.n_layer_nextn as u32));
    w.kv(&format!("{p}embedding_length"), Value::U32(hp.n_embd as u32));
    w.kv(&format!("{p}feed_forward_length"), Value::U32(hp.n_ffn as u32));
    // No `sensenova_loop.vocab_size`: the reference file doesn't carry it either, and the tokenizer
    // arrays below state the same fact. Writing it here would create a second source of truth.

    w.kv(&format!("{p}context_length"), Value::U32(hp.ctx_train as u32));
    w.kv(&format!("{p}attention.head_count"), Value::U32(hp.n_head as u32));
    w.kv(&format!("{p}attention.head_count_kv"), Value::U32(hp.n_head_kv as u32));
    w.kv(&format!("{p}attention.key_length"), Value::U32(hp.head_dim as u32));
    w.kv(&format!("{p}attention.value_length"), Value::U32(hp.head_dim as u32));
    w.kv(&format!("{p}attention.layer_norm_rms_epsilon"), Value::F32(hp.rms_eps));
    if hp.full_attention_interval > 0 {
        w.kv(
            &format!("{p}full_attention_interval"),
            Value::U32(hp.full_attention_interval as u32),
        );
    }
    w.kv(
        &format!("{p}attention.recurrent_layers"),
        Value::Arr(hp.is_recr.iter().map(|&r| Value::U32(r as u32)).collect()),
    );
    w.kv(&format!("{p}loop.start"), Value::U32(hp.loop_start as u32));
    w.kv(&format!("{p}loop.end"), Value::U32(hp.loop_end as u32));
    w.kv(&format!("{p}loop.count"), Value::U32(hp.loop_count as u32));
    w.kv(&format!("{p}mhc.start"), Value::U32(hp.mhc_start as u32));
    w.kv(&format!("{p}mhc.end"), Value::U32(hp.mhc_end as u32));
    w.kv(&format!("{p}mhc.streams"), Value::U32(hp.mhc_streams as u32));
    w.kv(&format!("{p}mhc.iterations"), Value::U32(hp.mhc_iters as u32));
    w.kv(&format!("{p}mhc.pre_scale"), Value::F32(hp.mhc_pre_scale));
    w.kv(&format!("{p}mhc.fixed_identity"), Value::Bool(hp.mhc_fixed_identity));
    w.kv(&format!("{p}rope.dimension_count"), Value::U32(hp.n_rot as u32));
    w.kv(
        &format!("{p}rope.dimension_sections"),
        Value::Arr(hp.rope_sections.iter().map(|&v| Value::U32(v)).collect()),
    );
    w.kv(&format!("{p}rope.freq_base"), Value::F32(hp.rope_base));
    w.kv(&format!("{p}rope.scaling.type"), Value::Str(hp.rope_type.clone()));
    w.kv(&format!("{p}rope.scaling.factor"), Value::F32(hp.yarn_factor));
    w.kv(
        &format!("{p}rope.scaling.original_context_length"),
        Value::U32(hp.ctx_orig as u32),
    );
    w.kv(&format!("{p}ssm.conv_kernel"), Value::U32(hp.d_conv as u32));
    w.kv(&format!("{p}ssm.state_size"), Value::U32(hp.d_state as u32));
    w.kv(&format!("{p}ssm.group_count"), Value::U32(hp.n_group as u32));
    w.kv(&format!("{p}ssm.time_step_rank"), Value::U32(hp.dt_rank as u32));
    w.kv(&format!("{p}ssm.inner_size"), Value::U32(hp.d_inner as u32));

    // The tokenizer (§1.5): the id space is identical to the GGUF's, so `sn tokenize`,
    // `Tools/chat-check.py` and the serving suite carry over.
    w.kv("tokenizer.ggml.model", Value::Str("gpt2".into()));
    w.kv("tokenizer.ggml.pre", Value::Str(tok.pre.clone()));
    w.kv(
        "tokenizer.ggml.tokens",
        Value::Arr(tok.tokens.iter().map(|t| Value::Str(t.clone())).collect()),
    );
    w.kv(
        "tokenizer.ggml.token_type",
        Value::Arr(tok.token_type.iter().map(|&t| Value::U32(t)).collect()),
    );
    w.kv(
        "tokenizer.ggml.merges",
        Value::Arr(tok.merges.iter().map(|m| Value::Str(m.clone())).collect()),
    );
    if let Some(t) = &tok.chat_template {
        w.kv("tokenizer.chat_template", Value::Str(t.clone()));
    }
    for (key, v) in [
        ("tokenizer.ggml.eos_token_id", tok.eos),
        ("tokenizer.ggml.padding_token_id", tok.pad),
        ("tokenizer.ggml.unknown_token_id", tok.unk),
    ] {
        if let Some(id) = v {
            w.kv(key, Value::U32(id));
        }
    }
    w.kv("tokenizer.ggml.add_bos_token", Value::Bool(tok.add_bos));
    w.kv("tokenizer.ggml.add_eos_token", Value::Bool(tok.add_eos));
    w.kv("tokenizer.ggml.normalizer.nfc", Value::Bool(tok.nfc));
    w.kv("tokenizer.ggml.clean_spaces", Value::Bool(tok.clean_spaces));
    Ok(())
}

/// The vocabulary tables, read out of `tokenizer.json` / `tokenizer_config.json` (§1.5).
pub struct TokenTables {
    pub tokens: Vec<String>,
    pub token_type: Vec<u32>,
    pub merges: Vec<String>,
    pub pre: String,
    pub chat_template: Option<String>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
    pub unk: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
    pub nfc: bool,
    pub clean_spaces: bool,
}

/// What an added token *is*, per the reference file: CONTROL if the checkpoint marks it special
/// *or* spells it `<|...|>`, USER_DEFINED otherwise. Neither test alone is right, and both failures
/// are present in this tokenizer: `<tts_pad>` is special but not `<|...|>`-spelled, and
/// `<|fim_prefix|>` is spelled that way but not marked special — the reference file calls both
/// CONTROL. The six USER_DEFINED are exactly the added tokens that are neither.
fn token_kind(special: bool, content: &str) -> u32 {
    if special || (content.starts_with("<|") && content.ends_with("|>")) {
        3
    } else {
        4
    }
}

pub fn read_token_tables(dir: &std::path::Path, vocab_size: usize) -> Result<TokenTables> {
    let tj = read_json(&dir.join("tokenizer.json"))?;
    let model = tj
        .get("model")
        .and_then(|m| m.as_obj())
        .ok_or_else(|| Error::msg("tokenizer.json has no model object"))?;
    let mtype = model
        .iter()
        .find(|(k, _)| k == "type")
        .and_then(|(_, v)| v.as_str())
        .unwrap_or("");
    require!(
        mtype == "BPE",
        Error::msg(format!("tokenizer.json model.type = {mtype}: only BPE is supported"))
    );
    let vocab = model
        .iter()
        .find(|(k, _)| k == "vocab")
        .and_then(|(_, v)| v.as_obj())
        .ok_or_else(|| Error::msg("tokenizer.json model has no vocab"))?;
    let mut by_id: Vec<(usize, String)> = vocab
        .iter()
        .map(|(piece, id)| (id.as_usize().unwrap_or(usize::MAX), piece.clone()))
        .collect();
    by_id.sort();
    require!(
        by_id.iter().enumerate().all(|(i, (id, _))| *id == i),
        Error::msg("tokenizer.json vocabulary ids are not 0..n contiguously")
    );
    let mut tokens: Vec<String> = by_id.into_iter().map(|(_, p)| p).collect();

    // Special tokens come from `added_tokens`, in id order, and set the token type.
    let mut types = vec![1u32; tokens.len()];
    if let Some(add) = tj.get("added_tokens").and_then(|a| a.as_arr()) {
        let mut add: Vec<&Json> = add.iter().collect();
        add.sort_by_key(|a| a.get("id").and_then(|v| v.as_usize()).unwrap_or(usize::MAX));
        for a in add {
            let id = a.get("id").and_then(|v| v.as_usize()).unwrap_or(usize::MAX);
            let content = a.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let special = a.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
            let kind = token_kind(special, content);
            while tokens.len() <= id {
                // The gap between the BPE vocabulary and `config.vocab_size`: the GGUF spells these
                // `[PAD<id>]` and marks them UNUSED.
                let i = tokens.len();
                tokens.push(format!("[PAD{i}]"));
                types.push(5);
            }
            tokens[id] = content.to_string();
            types[id] = kind;
        }
    }
    while tokens.len() < vocab_size {
        let i = tokens.len();
        tokens.push(format!("[PAD{i}]"));
        types.push(5);
    }
    require!(
        tokens.len() == vocab_size,
        Error::msg(format!(
            "tokenizer.json defines {} tokens after padding, config says {vocab_size}",
            tokens.len()
        ))
    );

    let mut merges: Vec<String> = Vec::new();
    if let Some(m) = model.iter().find(|(k, _)| k == "merges").and_then(|(_, v)| v.as_arr()) {
        for e in m {
            // `tokenizers` writes merges either as a two-element array or as "a b"; GGUF always
            // wants the space-joined string, which is what `bpe.rs` splits again.
            if let Some(a) = e.as_arr() {
                if a.len() == 2 {
                    merges.push(format!(
                        "{} {}",
                        a[0].as_str().unwrap_or(""),
                        a[1].as_str().unwrap_or("")
                    ));
                    continue;
                }
            }
            if let Some(s) = e.as_str() {
                merges.push(s.to_string());
            }
        }
    }

    // The pre-tokenizer: the engine implements the Qwen3.5 sequence, which is what this checkpoint
    // carries, so verify that rather than trusting the file's presence (§1.5).
    let pre_ok = || {
        tj.get("pre_tokenizer")
            .map(|p| p.dump())
            .map(|s| s.contains("\\p{L}") && s.contains("ByteLevel"))
            .unwrap_or(false)
    };
    require!(
        pre_ok(),
        Error::msg("tokenizer.json pre_tokenizer is not the Qwen (ByteLevel + letter/number split) sequence")
    );
    let nfc = tj
        .get("normalizer")
        .and_then(|n| n.get("type"))
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("NFC"))
        .unwrap_or(false);

    let tconf = match dir.join("tokenizer_config.json").is_file() {
        true => read_json(&dir.join("tokenizer_config.json"))?,
        false => Json::Null,
    };
    let id_of_piece = |piece: &str| tokens.iter().position(|t| t == piece).map(|i| i as u32);
    let eos = tconf
        .get("eos_token")
        .and_then(|v| v.as_str())
        .and_then(id_of_piece)
        .or_else(|| id_of_piece("<|im_end|>"));
    let pad = tconf
        .get("pad_token")
        .and_then(|v| v.as_str())
        .and_then(id_of_piece);
    let unk = tconf.get("unk_token").and_then(|v| v.as_str()).and_then(id_of_piece);
    let chat_template = if dir.join("chat_template.jinja").is_file() {
        Some(
            std::fs::read_to_string(dir.join("chat_template.jinja"))
                .map_err(|e| Error::msg(format!("chat_template.jinja: {e}")))?,
        )
    } else {
        None
    };
    let clean_spaces = tconf
        .get("clean_up_tokenization_spaces")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    Ok(TokenTables {
        tokens,
        token_type: types,
        merges,
        pre: "qwen35".into(),
        chat_template,
        eos,
        pad,
        unk,
        add_bos: false,
        add_eos: false,
        nfc,
        clean_spaces,
    })
}

/// Convert a checkpoint directory into an engine image.
pub fn convert(
    dir: &std::path::Path,
    out: &std::path::Path,
    opts: &Options,
) -> Result<(Report, Hyperparams)> {
    let t0 = std::time::Instant::now();
    let (cfg, mtp_cfg) = read_configs(dir)?;
    let hp = Hyperparams::from_hf_config(&cfg, mtp_cfg.as_ref())?;
    let plan = Plan::build(hp.clone())?;
    let main = Checkpoint::open(dir)?;
    let mtp_ckpt = if dir.join("mtp").is_dir() {
        Some(Checkpoint::open(dir.join("mtp"))?)
    } else {
        None
    };
    let namer = Namer {
        plan: &plan,
        out_rule: SlotRule::Gguf,
        main: &main,
        mtp: mtp_ckpt.as_ref(),
        opts: opts.clone(),
    };
    let specs = namer.manifest()?;

    // Classify every source tensor: used, or unused with a reason. An unattributed tensor is an
    // error here for exactly the reason `budget::build` refuses one there (§4.3).
    let mut used: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for s in &specs {
        match &s.job {
            Job::AwqGemm { parts } => {
                for p in parts {
                    used.insert(&p.qweight);
                    used.insert(&p.qzeros);
                    used.insert(&p.scales);
                }
            }
            Job::AwqRowMajor { qweight, qzeros, scales, .. } => {
                used.insert(qweight);
                used.insert(qzeros);
                used.insert(scales);
            }
            Job::Copy { src, .. } | Job::Quantize { src, .. } | Job::GdnVector { src, .. } => {
                used.insert(src);
            }
            Job::Widen { parts, .. } | Job::WidenRows { parts, .. } => {
                for p in parts {
                    used.insert(p);
                }
            }
            Job::WidenAdd1 { src, .. } | Job::WidenNegate { src, .. } => {
                used.insert(src);
            }
        }
    }
    let mut unused: Vec<(String, &'static str, u64)> = Vec::new();
    for name in main.names() {
        if used.contains(name.as_str()) {
            continue;
        }
        let reason = if name.starts_with("model.visual.") {
            "vision tower (never loaded)"
        } else if name.starts_with("model.language_model.loop_gate.") {
            "loop gate (loop_settings.use_gate = false)"
        } else {
            return Err(Error::msg(format!(
                "{}: no engine role consumes this checkpoint tensor",
                name
            )));
        };
        unused.push((name.clone(), reason, main.info(name)?.len));
    }
    if let Some(m) = &mtp_ckpt {
        for name in m.names() {
            if used.contains(name.as_str()) {
                continue;
            }
            // `mtp.norm.weight` is a copy of the trunk's final norm that the draft path never reads.
            let reason = if name == "mtp.norm.weight" {
                "draft block's spare norm (not read)"
            } else {
                return Err(Error::msg(format!(
                    "{}/{}: no engine role consumes this draft tensor",
                    dir.display(),
                    name
                )));
            };
            unused.push((format!("mtp/{name}"), reason, m.info(name)?.len));
        }
    }

    if opts.dry_run {
        return Ok((
            Report {
                tensors: specs.len(),
                stored_bytes: specs
                    .iter()
                    .map(|s| crate::qtypes::bytes_for_n(crate::qtypes::n_elements(&s.ne), s.ty).unwrap_or(0))
                    .sum(),
                source_tensors: main.n_tensors() + mtp_ckpt.as_ref().map(|m| m.n_tensors()).unwrap_or(0),
                source_bytes: main.data_bytes() + mtp_ckpt.as_ref().map(|m| m.data_bytes()).unwrap_or(0),
                unused,
                per_role: Vec::new(),
                seconds: t0.elapsed().as_secs_f64(),
                peak_rss: peak_rss(),
                quant_worst_err: 0.0,
            },
            hp,
        ));
    }

    let tok = read_token_tables(dir, hp.vocab)?;
    let source_tensors = main.n_tensors() + mtp_ckpt.as_ref().map(|m| m.n_tensors()).unwrap_or(0);
    let source_bytes = main.data_bytes() + mtp_ckpt.as_ref().map(|m| m.data_bytes()).unwrap_or(0);
    let mut w = Writer::create(out, opts.alignment)?;
    write_meta(&mut w, &hp, &tok)?;
    for s in &specs {
        w.reserve(&s.name, &s.ne, s.n_dims, s.ty)?;
    }
    w.finish_header()?;
    let dw = Arc::new(w.data_writer()?);

    // Repack + write, tensor by tensor, across worker threads. Each worker holds one source tensor's
    // bytes and one output buffer at a time, so peak host memory is `jobs x largest tensor`
    // (`Docs/awq-plan.md` §9's memory argument), and `write_at` is offset-addressed, so the order
    // workers finish in does not matter.
    let next = Arc::new(AtomicUsize::new(0));
    let timings = Arc::new(Mutex::new(Vec::<(String, u64, f64)>::new()));
    let worst_err = Arc::new(Mutex::new(0f32));
    let failed: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let jobs = if opts.jobs == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
    } else {
        opts.jobs
    };
    let specs = Arc::new(specs);
    let main = Arc::new(main);
    let mtp_ckpt = Arc::new(mtp_ckpt);
    std::thread::scope(|sc| {
        for _ in 0..jobs.min(32) {
            let (next, specs, main, mtp_ckpt, dw, timings, failed, worst_err) = (
                next.clone(),
                specs.clone(),
                main.clone(),
                mtp_ckpt.clone(),
                dw.clone(),
                timings.clone(),
                failed.clone(),
                worst_err.clone(),
            );
            sc.spawn(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= specs.len() {
                        break;
                    }
                    if failed.lock().unwrap().is_some() {
                        break;
                    }
                    let s = &specs[i];
                    let t = std::time::Instant::now();
                    match do_spec(&s.job, &main, mtp_ckpt.as_ref().as_ref(), s) {
                        Ok((bytes, err)) => {
                            if let Err(e) = dw.write_at(i, &bytes) {
                                *failed.lock().unwrap() = Some(e.to_string());
                                break;
                            }
                            timings.lock().unwrap().push((
                                s.role.clone(),
                                bytes.len() as u64,
                                t.elapsed().as_secs_f64() * 1000.0,
                            ));
                            if err > 0.0 {
                                let mut w = worst_err.lock().unwrap();
                                if err > *w {
                                    *w = err;
                                }
                            }
                        }
                        Err(e) => {
                            *failed.lock().unwrap() = Some(e.to_string());
                            break;
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = failed.lock().unwrap().clone() {
        return Err(Error::msg(format!("repack failed: {e}")));
    }
    w.finish()?;

    let mut by_role: BTreeMap<String, (u64, f64)> = BTreeMap::new();
    for (r, b, ms) in timings.lock().unwrap().iter() {
        let e = by_role.entry(r.clone()).or_insert((0, 0.0));
        e.0 += *b;
        e.1 += *ms;
    }
    let worst = *worst_err.lock().unwrap();
    Ok((
        Report {
            tensors: w.n_tensors(),
            stored_bytes: w.stored_bytes(),
            source_tensors,
            source_bytes,
            unused,
            per_role: by_role.into_iter().map(|(r, (b, ms))| (r, b, ms)).collect(),
            seconds: t0.elapsed().as_secs_f64(),
            peak_rss: peak_rss(),
            quant_worst_err: worst,
        },
        hp,
    ))
}

/// Produce one output tensor's bytes.
fn do_spec(
    job: &Job,
    main: &Checkpoint,
    mtp: Option<&Checkpoint>,
    spec: &Spec,
) -> Result<(Vec<u8>, f32)> {
    let ck = |name: &str| -> Result<&Checkpoint> {
        if main.has(name) {
            Ok(main)
        } else if let Some(m) = mtp {
            require!(m.has(name), Error::msg(format!("{name}: not in the main or the draft checkpoint")));
            Ok(m)
        } else {
            Err(Error::msg(format!("{name}: not in the checkpoint")))
        }
    };
    match job {
        Job::AwqGemm { parts } => {
            let groups = spec.ne[0] as usize / AWQ_GROUP;
            let mut dst = vec![0u8; spec.ne[1] as usize * groups * Q4AG_BYTES];
            let mut off = 0usize;
            for p in parts {
                let qw = ck(&p.qweight)?.read(&p.qweight)?;
                let qz = ck(&p.qzeros)?.read(&p.qzeros)?;
                let sc = ck(&p.scales)?.read(&p.scales)?;
                repack_awq_gemm(p, &qw, &qz, &sc, &mut dst, off);
                off += p.n;
            }
            Ok((dst, 0.0))
        }
        Job::AwqRowMajor { qweight, qzeros, scales, k, n } => {
            let groups = k / AWQ_GROUP;
            let mut dst = vec![0u8; n * groups * Q4AG_BYTES];
            let qw = ck(qweight)?.read(qweight)?;
            let qz = ck(qzeros)?.read(qzeros)?;
            let sc = ck(scales)?.read(scales)?;
            repack_awq_rowmajor(*k, *n, &qw, &qz, &sc, &mut dst);
            Ok((dst, 0.0))
        }
        Job::Copy { src, dtype } => {
            require!(
                dtype == "F32",
                Error::msg(format!("{}: a byte-for-byte copy needs an f32 source, got {dtype}", spec.name))
            );
            let b = ck(src)?.read(src)?;
            Ok((b, 0.0))
        }
        Job::Widen { parts, dtype } => {
            let mut bufs = Vec::with_capacity(parts.len());
            for p in parts {
                bufs.push(ck(p)?.read(p)?);
            }
            let refs: Vec<&[u8]> = bufs.iter().map(|b| b.as_slice()).collect();
            let n = crate::qtypes::n_elements(&spec.ne) as usize;
            let mut dst = vec![0u8; n * 4];
            repack_widen(dtype, &refs, &mut dst)?;
            Ok((dst, 0.0))
        }
        Job::WidenAdd1 { src, dtype } => {
            let b = ck(src)?.read(src)?;
            let n = crate::qtypes::n_elements(&spec.ne) as usize;
            let mut dst = vec![0u8; n * 4];
            repack_widen_add1(dtype, &[b.as_slice()], &mut dst)?;
            Ok((dst, 0.0))
        }
        Job::WidenNegate { src, dtype } => {
            let b = ck(src)?.read(src)?;
            let n = crate::qtypes::n_elements(&spec.ne) as usize;
            let mut dst = vec![0u8; n * 4];
            repack_widen(dtype, &[b.as_slice()], &mut dst)?;
            for w in dst.chunks_exact_mut(4) {
                let v = f32::from_le_bytes([w[0], w[1], w[2], w[3]]);
                w.copy_from_slice(&(-v).to_le_bytes());
            }
            Ok((dst, 0.0))
        }
        Job::WidenRows { parts, dtype, row_elems, perms } => {
            let mut bufs = Vec::with_capacity(parts.len());
            for p in parts {
                bufs.push(ck(p)?.read(p)?);
            }
            let refs: Vec<&[u8]> = bufs.iter().map(|b| b.as_slice()).collect();
            let pl: Vec<&[u32]> = perms.iter().map(|p| p.as_slice()).collect();
            let n = crate::qtypes::n_elements(&spec.ne) as usize;
            let mut dst = vec![0u8; n * 4];
            repack_widen_rows(dtype, &refs, *row_elems, &pl, &mut dst)?;
            Ok((dst, 0.0))
        }
        Job::GdnVector { src, dtype, exp_negate, groups } => {
            let b = ck(src)?.read(src)?;
            let n = crate::qtypes::n_elements(&spec.ne) as usize;
            let mut dst = vec![0u8; n * 4];
            repack_gdn_vector(dtype, &b, *exp_negate, *groups, &mut dst)?;
            Ok((dst, 0.0))
        }
        Job::Quantize { src, dtype } => {
            let b = ck(src)?.read(src)?;
            let blocks = crate::qtypes::n_elements(&spec.ne) as usize / Q4AG_BLOCK;
            let mut dst = vec![0u8; blocks * Q4AG_BYTES];
            let err = repack_quantize(dtype, &b, &mut dst);
            Ok((dst, err))
        }
    }
}

/// Peak resident set of this process, for the load-time report (`Docs/awq-plan.md` §11.6).
fn peak_rss() -> u64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: u64 = rest.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0);
                return kb * 1024;
            }
        }
    }
    0
}
