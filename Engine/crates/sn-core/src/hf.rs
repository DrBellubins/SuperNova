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

use crate::gguf::{DataWriter, Value, Writer};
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

/// Which norm convention to write. The two are both *measured*, against different files
/// (`Docs/awq-plan.md` §13): the bf16 checkpoint stores the un-shifted delta and the reference GGUF
/// stores `1 + delta` for every norm except `ssm_norm`, while the AWQ release carries the norm the
/// reference runtime loads with a bare `copy_`. A build that wants to compare byte-for-byte with the
/// reference GGUF - which is what `Docs/custom-quant-plan.md` §1's contract is - wants
/// [`NormRule::Plus1`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum NormRule {
    /// Whatever `SN_NORM_RULE` says, which is today's behaviour for `sn convert hf`: verbatim unless
    /// the environment asks for `+1`.
    #[default]
    Env,
    /// Store the checkpoint's value unchanged.
    Verbatim,
    /// Store `1 + checkpoint`, except for `ssm_norm`.
    Plus1,
}

/// Which rung of the encoder ladder (`Docs/custom-quant-plan.md` §2) a self-quantizing job uses.
/// Only the two rungs D4 scheduled exist: E0 min-max, and E1, the per-block MSE clip search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Encoder {
    /// E0: scale and zero point from the block's own min/max.
    #[default]
    MinMax,
    /// E1: grid-search how far short of each end the run of 16 levels stops, and keep the candidate
    /// with the smallest sum of squared errors. The payload is the grid size per axis
    /// (0 = `dq::CLIP_STEPS`).
    Clip(usize),
}

impl Encoder {
    /// The argument `dq::q4ag_encode_clip` wants, i.e. the grid size per axis; `0` means “use the
    /// default”, and only [`Encoder::MinMax`] means “do not search at all”. Conflating the two is a
    /// defect that a byte-for-byte comparison of a clipped image against a min-max image catches -
    /// the first build of one came out identical, because `Clip(0)` asked for a grid of zero size.
    pub fn clip_steps(&self) -> usize {
        match self {
            Encoder::MinMax => 0,
            Encoder::Clip(0) => crate::dq::CLIP_STEPS,
            Encoder::Clip(n) => *n,
        }
    }
    /// G0's bound, in units of the block's own lattice step: the worst error this encoder can make by
    /// construction, with the plan's 2x margin. E0's is half a step; E1 may put an outlier a whole
    /// clip (up to `CLIP_MAX` of the block's span = `15 x CLIP_MAX` steps) beyond the run's end. A
    /// weaker bound for E1 is the honest statement of what it does - it trades a bounded number of
    /// steps for a smaller error on the other 127 elements - and exceeding it is still a packing or
    /// dtype bug, which is what G0 is for.
    pub fn g0_bound_steps(&self) -> f32 {
        match self {
            Encoder::MinMax => 1.0,
            Encoder::Clip(_) => 2.0 * (0.5 + 15.0 * crate::dq::CLIP_MAX),
        }
    }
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
    /// Output tensor names that must come out `q4_ag128`. `sn convert quant` fills this from the
    /// `--ref` image's own block-quantised tensors, so "which tensors get encoded" is a fact read
    /// off the reference rather than a rule this file guesses at - and the two sets are compared
    /// before a byte is written (`Docs/custom-quant-plan.md` §1: the contract becomes a check).
    pub quant_names: std::collections::BTreeSet<String>,
    pub norm: NormRule,
    /// Rows per streaming chunk for a self-quantizing job. 0 = 4096, which is 32 MiB of bf16 in and
    /// 2 MiB of blocks out - the two `[248320, 4096]` tensors are 2.03 GiB each, so streaming is not
    /// an optimisation here, it is the requirement (§1.1's ≤ 2 GB RSS budget).
    pub chunk_rows: usize,
    /// The encoder rung for `Job::Quantize`; see [`Encoder`].
    pub encoder: Encoder,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            mtp: MtpQuant::Quantize,
            jobs: 0,
            alignment: 32,
            dry_run: false,
            quant_names: std::collections::BTreeSet::new(),
            norm: NormRule::default(),
            chunk_rows: 0,
            encoder: Encoder::default(),
        }
    }
}

impl Options {
    /// The streaming chunk in rows.
    pub fn rows_per_chunk(&self) -> usize {
        if self.chunk_rows == 0 {
            4096
        } else {
            self.chunk_rows
        }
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

/// A plain (not pre-quantised) 2-D source feeding a self-quantized output matrix: `<module>.weight`
/// as torch writes it, `[n, k]` row-major. The engine's `ne` is `[k, n]`, and one row of the source
/// *is* one row of the destination, so a `q4_ag128` block is 128 consecutive source elements - the
/// encode never has to transpose, only to stream.
#[derive(Clone, Debug, Default)]
pub struct QuantSrc {
    pub src: String,
    pub dtype: String,
    /// The contiguous (engine `ne[0]`) extent.
    pub k: usize,
    /// The rows this part owns inside the concatenated output.
    pub n: usize,
    /// `row_perm[source_row] = destination row`, both counted inside this part (the caller adds the
    /// concatenation offset). Empty is the identity. Same direction as [`AwqGemmSrc::row_perm`],
    /// because the repack writes in source order either way.
    pub row_perm: Vec<u32>,
    /// `kblk_perm[destination block] = source block`. Empty is the identity. Whole 128-element
    /// blocks only, exactly as in [`AwqGemmSrc::kblk_perm`] - the GDN V reorder is head-aligned and a
    /// head is one block here.
    pub kblk_perm: Vec<u32>,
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
    /// Widen, then add 1. Every norm weight of this architecture except `ssm_norm`: the checkpoint
    /// stores the un-shifted delta and the reference file (and therefore `forward.rs`'s rmsnorm)
    /// stores `1 + delta`. See [`Namer::norm`] and [`norm_job`].
    WidenAdd1 { src: String, dtype: String },
    /// Widen, then reorder fixed-size rows of each source (and concatenate the parts). The GDN conv
    /// taps and the beta/alpha rows, which the reference file keeps in tiled V-head order.
    WidenRows { parts: Vec<String>, dtype: String, row_elems: usize, perms: Vec<Vec<u32>> },
    /// Self-quantize plain sources onto `q4_ag128` with [`crate::dq::q4ag_encode] (min-max affine,
    /// step E0 of `Docs/custom-quant-plan.md` §2), concatenated along the output dimension `n` in the
    /// order given. Two producers: the draft block, which ships unquantized (§10 of `awq-plan.md`),
    /// and every block-quantised role of a bf16 checkpoint (`Docs/custom-quant-plan.md` §1.1), which
    /// is the whole point of this job. Encoded one block at a time and streamed by rows.
    Quantize { parts: Vec<QuantSrc> },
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
    /// The largest absolute error the self-quantization introduced (0 with `MtpQuant::F32` and no
    /// block-quantised role).
    pub quant_worst_err: f32,
    /// Per self-quantized tensor: the encoder's own report, which is gate G0 of
    /// `Docs/custom-quant-plan.md` §4. Mean/worst are absolute errors **against the source**.
    pub quant: Vec<QuantStat>,
    /// One row per output tensor - name, role, dims, element type, and the job chosen to fill it.
    /// Always filled: it is the audit surface `--dry-run` prints (§1.1's "the role table for all 490
    /// tensors before a byte is written") and the element-type census the banners want.
    pub table: Vec<TableRow>,
    /// Bytes each source shard actually gave up, by path (`SN_LOAD_TRACE`). Streaming makes this a
    /// different number from the checkpoint's size, and §7's budget is stated in it.
    pub reads: Vec<(String, u64)>,
}

/// One row of the manifest table.
#[derive(Clone, Debug)]
pub struct TableRow {
    pub name: String,
    pub role: String,
    pub ne: [u64; 4],
    pub n_dims: u32,
    pub ty: u32,
    /// A short name for the job: `awq-gemm`, `awq-row-major`, `copy`, `widen`, `widen+1`,
    /// `widen-rows`, `gdn-vector`, `quantize`.
    pub job: &'static str,
    /// The checkpoint tensors it reads.
    pub src: Vec<String>,
}

/// The job's name and the sources it reads, for [`TableRow`].
fn job_row(job: &Job) -> (&'static str, Vec<String>) {
    match job {
        Job::AwqGemm { parts } => (
            "awq-gemm",
            parts.iter().flat_map(|p| [p.qweight.clone(), p.qzeros.clone(), p.scales.clone()]).collect(),
        ),
        Job::AwqRowMajor { qweight, qzeros, scales, .. } => {
            ("awq-row-major", vec![qweight.clone(), qzeros.clone(), scales.clone()])
        }
        Job::Copy { src, .. } => ("copy", vec![src.clone()]),
        // A reorder plus `exp` for `A_log`: more than a copy, and worth naming in the table.
        Job::GdnVector { src, .. } => ("gdn-vector", vec![src.clone()]),
        Job::Widen { parts, .. } => ("widen", parts.clone()),
        Job::WidenRows { parts, .. } => ("widen-rows", parts.clone()),
        Job::WidenAdd1 { src, .. } => ("widen+1", vec![src.clone()]),
        Job::Quantize { parts } => ("quantize", parts.iter().map(|p| p.src.clone()).collect()),
    }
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
            // elementwise kernel and `Mat::row_f32` keeps working (§4.3) - unless this tensor's role
            // is block-quantised in the image we are matching, in which case it is encoded instead.
            let quant = self.quantisable(&out_name, &ne, n_dims);
            let job = if quant {
                Job::Quantize {
                    parts: vec![QuantSrc {
                        src: src.clone(),
                        dtype: info.dtype.clone(),
                        k: ne[0] as usize,
                        n: ne[1] as usize,
                        ..Default::default()
                    }],
                }
            } else if info.dtype == "F32" {
                Job::Copy { src: src.clone(), dtype: info.dtype.clone() }
            } else {
                Job::Widen { parts: vec![src], dtype: info.dtype.clone() }
            };
            Ok(Some(Spec {
                name: out_name,
                role: role.to_string(),
                ne,
                n_dims,
                ty: if quant { ty::Q4_AG128 } else { ty::F32 },
                job,
            }))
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
        let mut plain: Vec<(String, usize)> = Vec::new();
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
                plain.push((src, nn));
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
        } else if self.quantisable(&out_name, &[k as u64, n as u64, 1, 1], 2) {
            Ok(Some(Spec {
                name: out_name,
                role: role.to_string(),
                ne: [k as u64, n as u64, 1, 1],
                n_dims: 2,
                ty: ty::Q4_AG128,
                job: Job::Quantize {
                    parts: plain
                        .into_iter()
                        .map(|(s, nn)| QuantSrc {
                            src: s,
                            dtype: dtype.clone(),
                            k,
                            n: nn,
                            ..Default::default()
                        })
                        .collect(),
                },
            }))
        } else {
            Ok(Some(Spec {
                name: out_name,
                role: role.to_string(),
                ne: [k as u64, n as u64, 1, 1],
                n_dims: 2,
                ty: ty::F32,
                job: Job::Widen { parts: plain.into_iter().map(|(s, _)| s).collect(), dtype },
            }))
        }
    }

    /// A norm weight, in the convention this engine and the reference file use.
    ///
    /// The checkpoint stores the *delta* around 1 and the GGUF stores `1 + delta`: the fork's
    /// converter writes `data_torch + 1` for every `*norm.weight` except
    /// `linear_attn.norm.weight` (`conversion/qwen.py`, in `modify_tensors`, just above the GDN
    /// reorders). Measured against the bf16 source over all 33 blocks, that rule is exact to zero
    /// (`max |image - (hf + 1)| = 0` for `attn_norm`, `post_attention_norm`, `attn_q_norm`,
    /// `attn_k_norm`, `output_norm`; `max |image - hf| = 0` for `ssm_norm`) - see
    /// `Docs/awq-plan.md` §13. Getting this wrong is not a rounding difference: every rmsnorm in the
    /// model is off by one, and the model emits uniform garbage (`Docs/awq-plan.md` §12E).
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
            job: norm_job(self.opts.norm, &hf, &info.dtype, role),
        }))
    }

    /// Would this output tensor be self-quantized? True exactly when the caller's contract - the
    /// `--ref` image's block-quantised tensor names, in [`Options::quant_names`] - asks for it *and*
    /// the source can supply it: 2-D, with a contiguous extent that is a whole number of 128-element
    /// blocks. Keying on the output name is what makes the reference file, and not a glob in this
    /// source, the thing that decides which tensors get encoded.
    fn quantisable(&self, out_name: &str, ne: &[u64; 4], n_dims: u32) -> bool {
        n_dims == 2 && ne[0] % Q4AG_BLOCK as u64 == 0 && self.opts.quant_names.contains(out_name)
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
            // The same decisions for a self-quantized role: the reorder is a property of the role,
            // and the encoder must not be the thing that quietly drops it.
            (Job::Quantize { parts }, Gdn::QkvRows) if parts.len() == 2 => {
                parts[0].row_perm = self.v_row_perm(2 * hp.n_k_heads * hp.d_k);
                parts[1].row_perm = self.v_row_perm(0);
            }
            (Job::Quantize { parts }, Gdn::VRows) => {
                for p in parts.iter_mut() {
                    p.row_perm = self.v_row_perm(0);
                }
            }
            (Job::Quantize { parts }, Gdn::VCols) => {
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
            (Job::Quantize { parts }, Gdn::BetaRows) => {
                let perm = invert(&v_head_perm(hp, 1));
                for p in parts.iter_mut() {
                    p.row_perm = perm.clone();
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
                    // **[beta, alpha] = [in_proj_b, in_proj_a]**, in that order. The reference file
                    // fuses `ssm_beta_alpha` as `[ssm_beta | ssm_alpha]` (llama.cpp's
                    // `conversion/qwen.py` fusion table, and `gguf-py`'s own note "[ssm_beta |
                    // ssm_alpha]"), beta is `in_proj_b`, and measuring the reference against the
                    // bf16 source row-for-row puts `in_proj_b`'s rows at `blk.N.ssm_beta_alpha[0..32]`
                    // and `in_proj_a`'s at `[32..64]` - which is also what `forward.rs` reads
                    // (`beta = ba[..n_v_heads]`). Listing `a` first is a silent swap of beta and
                    // alpha, and it sat here until the source was measured.
                    [self.hf_base(slot, "linear_attn.in_proj_b"), self.hf_base(slot, "linear_attn.in_proj_a")],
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
                    Job::Quantize {
                        parts: vec![QuantSrc {
                            src: src.clone(),
                            dtype: info.dtype.clone(),
                            k: ne[0] as usize,
                            n: ne[1] as usize,
                            ..Default::default()
                        }],
                    }
                } else if role.ends_with("norm") {
                    // The draft block's norms follow the trunk's convention, per family, and the draft
                    // path reads them the same way (`norm_job`).
                    norm_job(self.opts.norm, &src, &info.dtype, role)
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
        ] {
            plain(role, "weight", suffix)?;
        }
        // The draft block's shared head norm is `mtp.main_norm.weight` in the AWQ release - where
        // `mtp.norm.weight` is a spare the draft path never reads - and `mtp.norm.weight` when the
        // draft block ships inline: measured against the reference file, `blk.56.nextn.shared_head_norm`
        // is `mtp.norm.weight + 1` with zero residual (corr 1.00000), and that tensor is *not* a copy
        // of the trunk's final norm (they differ by 0.318 mean, corr 0.88). Prefer the explicit name.
        let shared =
            if ck.has("mtp.main_norm.weight") { "main_norm.weight" } else { "norm.weight" };
        plain("nextn.shared_head_norm", "weight", shared)?;
        Ok(())
    }

    /// The manifest: every tensor the plan will ask for, in a deterministic order (global tensors,
    /// then blocks by ascending slot, then the draft block).
    pub fn manifest(&self) -> Result<Vec<Spec>> {
        let hp = &self.plan.hp;
        let mut specs: Vec<Spec> = Vec::new();

        // --- global tensors ------------------------------------------------------------------
        // `embed_tokens` is the only tensor the AWQ release packs `row_major` - the shape of its
        // `qweight` says so. A bf16 checkpoint ships it as a plain `[vocab, n_embd]` weight, and it
        // is encoded here like any other block-quantised role. `quantization_config` is a hint that
        // may be absent; the tensors present decide (§1.1), so both paths are tried in order.
        let emb = "model.language_model.embed_tokens";
        if self.main.has(&format!("{emb}.qweight")) {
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
        } else {
            let want = [hp.n_embd as u64, hp.vocab as u64, 1, 1];
            let s = self
                .weight(self.main, emb, "token_embd.weight", self.plan.token_embd())?
                .ok_or_else(|| {
                    Error::msg(format!(
                        "the checkpoint has neither {emb}.qweight nor {emb}.weight"
                    ))
                })?;
            require!(
                s.ne == want,
                Error::msg(format!(
                    "{emb}.weight is {:?} here, expected [{}, {}] (n_embd, vocab)",
                    s.ne, hp.n_embd, hp.vocab
                ))
            );
            specs.push(s);
        }
        if self.main.has("lm_head.qweight") {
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
        } else {
            let want = [hp.n_embd as u64, hp.vocab as u64, 1, 1];
            let s = self
                .weight(self.main, "lm_head", "output.weight", self.plan.output())?
                .ok_or_else(|| Error::msg("the checkpoint has neither lm_head.qweight nor lm_head.weight"))?;
            require!(
                s.ne == want,
                Error::msg(format!(
                    "lm_head.weight is {:?} here, expected [{}, {}] (n_embd, vocab)",
                    s.ne, hp.n_embd, hp.vocab
                ))
            );
            specs.push(s);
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
                job: norm_job(self.opts.norm, hf, &info.dtype, name),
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
        // The per-group scale and zero point, once per output column. Every byte here belongs to the
        // *source* group `sg` this destination group was just filled from - reading them from `gi`
        // instead is invisible while the permutation is the identity (which is every tensor except
        // the V-reordered `out_proj`), and corrupts the scale's high byte and seven of the eight zero
        // points the moment a group moves.
        for jj in 0..src_words {
            let zword = u32::from_le_bytes([
                qz[(sg * src_words + jj) * 4],
                qz[(sg * src_words + jj) * 4 + 1],
                qz[(sg * src_words + jj) * 4 + 2],
                qz[(sg * src_words + jj) * 4 + 3],
            ]);
            for c in 0..8 {
                let jc = jj * 8 + c;
                let row = (n_off + dst_row(jc)) * (groups * Q4AG_BYTES);
                let b = row + gi * Q4AG_BYTES;
                let sh = u16::from_le_bytes([sc[(sg * n + jc) * 2], sc[(sg * n + jc) * 2 + 1]]);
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

/// The norm convention, by role and by rule.
///
/// Measured against the bf16 source checkpoint (`Tools/orig-audit.py --mode norms`, recorded in
/// `Docs/awq-plan.md` §13): the reference file is `checkpoint + 1` with a **zero** residual for all
/// 33 blocks of `attn_norm`, `post_attention_norm`, `attn_q_norm`, `attn_k_norm` and `output_norm`,
/// and `ssm_norm` is stored unchanged. There is no negated family - an earlier revision of this
/// table negated `post_attention_norm` on the strength of a comparison against the AWQ *release*
/// rather than against the checkpoint the release claims to derive from, and that comparison is
/// void: the AWQ tensors turn out not to be a quantisation of this checkpoint at all (§13).
///
/// [`NormRule::Env`] (the default, and `sn convert hf`) keeps the historical behaviour: **verbatim**,
/// because a checkpoint-native bridge follows the conventions of the runtime that ships with the
/// checkpoint, and LightLLM's `sensenova_loop` loads norm weights with a bare `copy_` and multiplies
/// by them in `mhc/pre_norm.py` - no shift, no sign flip. Set `SN_NORM_RULE=gguf` for the `+1` rule,
/// or pass [`NormRule::Plus1`] explicitly, which is what `sn convert quant` does because the image it
/// has to match is the reference GGUF.
fn norm_job(rule: NormRule, src: &str, dtype: &str, role: &str) -> Job {
    let plus1 = match rule {
        NormRule::Verbatim => false,
        NormRule::Plus1 => true,
        NormRule::Env => {
            std::env::var("SN_NORM_RULE").is_ok_and(|v| v == "gguf" || v == "plus1")
        }
    };
    if !plus1 || role.contains("ssm_norm") {
        Job::Widen { parts: vec![src.to_string()], dtype: dtype.to_string() }
    } else {
        Job::WidenAdd1 { src: src.to_string(), dtype: dtype.to_string() }
    }
}

/// Widen to f32, then add 1 in place. `repack_widen` has already written the destination, so the
/// shift is a pass over it. Selected by [`norm_job`].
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

/// Self-quantize (awq-plan §10 for the draft block, `Docs/custom-quant-plan.md` §1.1 for every
/// block-quantised role of a bf16 checkpoint): one 128-element block at a time, streamed by rows.
///
/// There is no transpose here, and that is the point: the source is torch `[n, k]` row-major and a
/// `q4_ag128` row is the same `k` elements in the same order, so one block is 128 *consecutive*
/// source elements and a row is exactly `k / 128` blocks. Peak host memory is one row chunk, which
/// is what keeps a 2.03 GiB `embed_tokens` inside the §7 budget.
#[derive(Clone, Debug)]
pub struct QuantStat {
    pub name: String,
    pub blocks: u64,
    /// Mean and worst absolute error the encoder introduced, **against the source**.
    pub mean_err: f64,
    pub worst_err: f32,
    /// The largest block scale written: `2 x` that scale is the bound a correct 4-bit encoding of
    /// these values cannot exceed (G0 of `Docs/custom-quant-plan.md` §4), because the worst error a
    /// min-max fit makes is half its own step and no step here is wider than the widest.
    pub max_scale: f32,
    /// The same worst error measured **in the block's own lattice steps**, which is the unit G0 and
    /// G1 are stated in and the only unit that compares two encoders (or two formats) honestly: a
    /// step is a different absolute distance per block. E0 measures 0.5 here by construction; the
    /// round-trip test in `dq` pins that, and this field is the same fact measured on real data.
    pub worst_steps: f32,
    /// The bound [`Encoder::g0_bound_steps`] the encoder that produced this stat is held to.
    pub g0_bound: f32,
    pub ms: f64,
}

impl QuantStat {
    /// G0: did the encoder stay inside the arithmetic it is allowed? A failure is a packing or dtype
    /// bug, never a quality opinion.
    pub fn within_bound(&self) -> bool {
        self.worst_steps <= self.g0_bound + f32::EPSILON
    }
}

/// Widen a run of stored scalars into f32. The three types a checkpoint actually writes are
/// specialised; everything else goes through the byte-at-a-time [`widen_into`].
fn widen_f32(dtype: &str, src: &[u8], dst: &mut [f32]) -> Result<()> {
    require!(
        decode_count(dtype, src.len()) == dst.len(),
        Error::msg(format!(
            "widen_f32: {dtype} gives {} elements into a {}-element row",
            decode_count(dtype, src.len()),
            dst.len()
        ))
    );
    match dtype {
        "BF16" => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = f32::from_bits(u32::from_le_bytes([0, 0, c[0], c[1]]));
            }
        }
        "F16" => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = crate::dq::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        "F32" => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        other => {
            let esz = crate::safetensors::elem_size(other).ok_or_else(|| {
                Error::msg(format!("widen_f32: unsupported dtype {other}"))
            })?;
            let mut tmp = [0u8; 4];
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(esz)) {
                widen_into(other, c, &mut tmp);
                *d = f32::from_le_bytes(tmp);
            }
        }
    }
    Ok(())
}

/// What a streaming self-quantizing job streams and with which encoder. Bundled because the encoder
/// rung and the chunk size are both job configuration, and passing them as separate parameters pushed
/// `quantise_stream` past a readable number of arguments.
#[derive(Clone, Copy, Debug)]
pub struct StreamCfg {
    /// Rows per chunk.
    pub chunk: usize,
    /// 0 = min-max (E0); otherwise the clip grid per axis (E1).
    pub clip: usize,
    /// The G0 bound that encoder is held to, in lattice steps.
    pub g0_bound: f32,
}

/// Encode one output matrix from its plain sources and write it, chunk by chunk, into `dw`.
///
/// Every destination row is written exactly once: a row permutation that sent two source rows to one
/// row (or dropped a row) used to be a silent corruption, and here it is a hard error naming the row.
fn quantise_stream(
    parts: &[QuantSrc],
    main: &Checkpoint,
    mtp: Option<&Checkpoint>,
    spec: &Spec,
    dw: &DataWriter,
    idx: usize,
    cfg: StreamCfg,
) -> Result<QuantStat> {
    let t0 = std::time::Instant::now();
    let (chunk, clip, g0_bound) = (cfg.chunk, cfg.clip, cfg.g0_bound);
    let ne1 = spec.ne[1] as usize;
    require!(
        spec.ne[0] as usize % Q4AG_BLOCK == 0,
        Error::msg(format!("{}: a contiguous extent of {} is not a whole number of blocks", spec.name, spec.ne[0]))
    );
    let mut written = vec![false; ne1];
    let (mut blocks, mut sum, mut worst, mut max_scale) = (0u64, 0f64, 0f32, 0f32);
    let mut worst_steps = 0f32;
    let mut n_off = 0usize;
    for p in parts {
        let ck = ckpt(main, mtp, &p.src)?;
        let esz = crate::safetensors::elem_size(&p.dtype).ok_or_else(|| {
            Error::msg(format!("{}: unsupported source dtype {}", p.src, p.dtype))
        })?;
        require!(
            p.k % Q4AG_BLOCK == 0,
            Error::msg(format!("{}: k = {k} is not a whole number of blocks", p.src, k = p.k))
        );
        let (row_in, nb) = (p.k * esz, p.k / Q4AG_BLOCK);
        let row_out = nb * Q4AG_BYTES;
        require!(
            p.row_perm.is_empty() || p.row_perm.len() == p.n,
            Error::msg(format!("{}: a {}-entry row permutation for {} rows", p.src, p.row_perm.len(), p.n))
        );
        require!(
            p.kblk_perm.is_empty() || p.kblk_perm.len() == nb,
            Error::msg(format!("{}: a {}-entry block permutation for {} blocks", p.src, p.kblk_perm.len(), nb))
        );
        let rows = chunk.min(p.n);
        let mut src = vec![0u8; row_in * rows];
        let mut row = vec![0f32; p.k];
        let mut dst = vec![0u8; row_out];
        let mut blk = [0u8; Q4AG_BYTES];
        let mut r0 = 0usize;
        while r0 < p.n {
            let r1 = (r0 + rows).min(p.n);
            let take = (r1 - r0) * row_in;
            ck.read_window_into(&p.src, (r0 * row_in) as u64, &mut src[..take])?;
            for (i, sr) in (r0..r1).enumerate() {
                widen_f32(&p.dtype, &src[i * row_in..(i + 1) * row_in], &mut row)?;
                let d = n_off + if p.row_perm.is_empty() { sr } else { p.row_perm[sr] as usize };
                require!(
                    d < ne1 && !written[d],
                    Error::msg(format!(
                        "{}: source row {sr} of {} maps to destination row {d}, which is {}",
                        spec.name, p.src, if d >= ne1 { "outside the tensor" } else { "already written" }
                    ))
                );
                written[d] = true;
                for b in 0..nb {
                    let sb = if p.kblk_perm.is_empty() { b } else { p.kblk_perm[b] as usize };
                    let e = if clip == 0 {
                        crate::dq::q4ag_encode(&row[sb * Q4AG_BLOCK..][..Q4AG_BLOCK], &mut blk)
                    } else {
                        crate::dq::q4ag_encode_clip(
                            &row[sb * Q4AG_BLOCK..][..Q4AG_BLOCK],
                            &mut blk,
                            clip,
                        )
                    };
                    let at = b * Q4AG_BYTES;
                    dst[at..at + Q4AG_BYTES].copy_from_slice(&blk);
                    let sc = crate::dq::f16_to_f32(u16::from_le_bytes([
                        dst[at + Q4AG_SCALE],
                        dst[at + Q4AG_SCALE + 1],
                    ]));
                    blocks += 1;
                    sum += f64::from(e);
                    if e > worst {
                        worst = e;
                    }
                    if sc > max_scale {
                        max_scale = sc;
                    }
                    if sc > 0.0 {
                        worst_steps = worst_steps.max(e / sc);
                    }
                }
                dw.write_chunk_at(idx, (d * row_out) as u64, &dst)?;
            }
            r0 = r1;
        }
        n_off += p.n;
    }
    if let Some(d) = written.iter().position(|w| !*w) {
        return Err(Error::msg(format!(
            "{}: destination row {d} was never written - the row permutations do not cover the tensor",
            spec.name
        )));
    }
    Ok(QuantStat {
        name: spec.name.clone(),
        blocks,
        mean_err: sum / blocks.max(1) as f64,
        worst_err: worst,
        max_scale,
        worst_steps,
        g0_bound,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Which checkpoint holds a name: the trunk's, or the draft block's.
fn ckpt<'a>(main: &'a Checkpoint, mtp: Option<&'a Checkpoint>, name: &str) -> Result<&'a Checkpoint> {
    if main.has(name) {
        return Ok(main);
    }
    if let Some(m) = mtp {
        require!(m.has(name), Error::msg(format!("{name}: not in the main or the draft checkpoint")));
        return Ok(m);
    }
    Err(Error::msg(format!("{name}: not in the checkpoint")))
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

/// Convert a checkpoint directory into an engine image, deriving the metadata from `config.json`.
pub fn convert(
    dir: &std::path::Path,
    out: &std::path::Path,
    opts: &Options,
) -> Result<(Report, Hyperparams)> {
    convert_impl(dir, out, opts, None)
}

/// Convert a **bf16 / f16 checkpoint** into an image whose block-quantised tensors are encoded here,
/// from the source, onto `q4_ag128` (`Docs/custom-quant-plan.md` §1.1). The reference image decides
/// two things and neither is a guess made in this file:
///
/// * **which tensors get encoded** - every name the reference stores block-quantised (`q4_k` / `q6_k`
///   / `q4_ag128`) must come out `q4_ag128` here, and the two sets are compared before a byte is
///   written; and
/// * **the metadata and tokenizer block**, which are copied from the reference verbatim (apart from
///   the quantization description, which would otherwise lie) so that `--ref-tokens`, `sn score` and
///   the golden corpus stay comparable (§1's artifact contract).
///
/// The norms get the reference's `+1` convention, because that is what was measured against this
/// checkpoint.
pub fn convert_quant(
    dir: &std::path::Path,
    out: &std::path::Path,
    reference: &std::path::Path,
    mut opts: Options,
) -> Result<(Report, Hyperparams)> {
    let r = crate::gguf::Gguf::open(reference)?;
    opts.quant_names = r
        .tensors()
        .iter()
        .filter(|t| {
            matches!(t.ty, crate::qtypes::ty::Q4_K | crate::qtypes::ty::Q6_K | ty::Q4_AG128)
        })
        .map(|t| t.name.clone())
        .collect();
    require!(
        !opts.quant_names.is_empty(),
        Error::msg(format!(
            "{} has no block-quantised tensor, so it cannot state which tensors an image should encode",
            reference.display()
        ))
    );
    opts.norm = NormRule::Plus1;
    convert_impl(dir, out, &opts, Some(&r))
}

/// The contract check: the manifest's `q4_ag128` names must be exactly the reference's.
fn check_contract(specs: &[Spec], want: &std::collections::BTreeSet<String>) -> Result<()> {
    if want.is_empty() {
        return Ok(());
    }
    let got: std::collections::BTreeSet<&str> =
        specs.iter().filter(|s| s.ty == ty::Q4_AG128).map(|s| s.name.as_str()).collect();
    let list = |v: Vec<String>| {
        let head = v.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
        if v.len() > 5 {
            format!("{head} (and {} more)", v.len() - 5)
        } else {
            head
        }
    };
    let missing: Vec<String> =
        want.iter().filter(|n| !got.contains(&n.as_str())).cloned().collect();
    require!(
        missing.is_empty(),
        Error::msg(format!(
            "the reference block-quantises {} tensor(s) this checkpoint does not encode: {}. A source \
             extent that is not a whole number of 128-element blocks, or `--mtp f32`, does this.",
            missing.len(),
            list(missing)
        ))
    );
    let extra: Vec<String> =
        got.iter().filter(|n| want.get::<str>(n).is_none()).map(|n| n.to_string()).collect();
    require!(
        extra.is_empty(),
        Error::msg(format!(
            "this manifest encodes {} tensor(s) the reference keeps unquantized: {}",
            extra.len(),
            list(extra)
        ))
    );
    Ok(())
}

fn convert_impl(
    dir: &std::path::Path,
    out: &std::path::Path,
    opts: &Options,
    reference: Option<&crate::gguf::Gguf>,
) -> Result<(Report, Hyperparams)> {
    let t0 = std::time::Instant::now();
    let (cfg, mtp_cfg) = read_configs(dir)?;
    let main = Checkpoint::open(dir)?;
    let mtp_ckpt = if dir.join("mtp").is_dir() {
        Some(Checkpoint::open(dir.join("mtp"))?)
    } else {
        None
    };
    // A checkpoint that ships its draft block inside the main shards (`mtp.*` names in the same
    // directory, which is how the bf16 release does it) has no `mtp/config.json`: the depth comes
    // from this config's `text_config.mtp_num_hidden_layers` (`plan.rs`), the tensors here are the
    // evidence the block exists, and the draft block is read from this same checkpoint.
    let inline_mtp = mtp_ckpt.is_none() && main.names().iter().any(|n| n.starts_with("mtp."));
    let hp = Hyperparams::from_hf_config(&cfg, mtp_cfg.as_ref())?;
    let plan = Plan::build(hp.clone())?;
    let namer = Namer {
        plan: &plan,
        out_rule: SlotRule::Gguf,
        main: &main,
        mtp: mtp_ckpt.as_ref().or(if inline_mtp { Some(&main) } else { None }),
        opts: opts.clone(),
    };
    let specs = namer.manifest()?;
    let table: Vec<TableRow> = specs
        .iter()
        .map(|s| {
            let (job, src) = job_row(&s.job);
            TableRow { name: s.name.clone(), role: s.role.clone(), ne: s.ne, n_dims: s.n_dims, ty: s.ty, job, src }
        })
        .collect();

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
            Job::Copy { src, .. } | Job::GdnVector { src, .. } => {
                used.insert(src);
            }
            Job::Quantize { parts } => {
                for p in parts {
                    used.insert(&p.src);
                }
            }
            Job::Widen { parts, .. } | Job::WidenRows { parts, .. } => {
                for p in parts {
                    used.insert(p);
                }
            }
            Job::WidenAdd1 { src, .. } => {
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

    check_contract(&specs, &opts.quant_names)?;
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
                quant: specs
                    .iter()
                    .filter(|s| s.ty == ty::Q4_AG128)
                    .map(|s| QuantStat {
                        name: s.name.clone(),
                        blocks: crate::qtypes::n_elements(&s.ne) / Q4AG_BLOCK as u64,
                        mean_err: 0.0,
                        worst_err: 0.0,
                        max_scale: 0.0,
                        worst_steps: 0.0,
                        g0_bound: opts.encoder.g0_bound_steps(),
                        ms: 0.0,
                    })
                    .collect(),
                reads: Vec::new(),
                table: table.clone(),
            },
            hp,
        ));
    }

    let source_tensors = main.n_tensors() + mtp_ckpt.as_ref().map(|m| m.n_tensors()).unwrap_or(0);
    let source_bytes = main.data_bytes() + mtp_ckpt.as_ref().map(|m| m.data_bytes()).unwrap_or(0);
    let mut w = Writer::create(out, opts.alignment)?;
    match reference {
        // §1's artifact contract: every KV pair - `general.architecture`, the whole tokenizer block
        // with `tokenizer.ggml.pre = nova2.5-bpe`, the rope and mHC scalars - comes from the
        // reference file, never rebuilt here. Only the description of the encoding is ours, because
        // the reference's would claim a different one.
        Some(r) => {
            require!(
                r.arch()? == hp.arch,
                Error::msg(format!(
                    "{} is a {} model, this checkpoint is {}",
                    r.path().display(),
                    r.arch()?,
                    hp.arch
                ))
            );
            for key in ["sensenova_loop.block_count", "sensenova_loop.embedding_length"] {
                let theirs = r.opt_u32(key);
                let mine = if key.ends_with("block_count") { hp.n_layer_all } else { hp.n_embd };
                require!(
                    theirs == Some(mine as u32),
                    Error::msg(format!(
                        "{key}: {} says {theirs:?}, this checkpoint's config derives {mine}",
                        r.path().display()
                    ))
                );
            }
            for (k, v) in r.kv() {
                if !matches!(k.as_str(), "general.file_type" | "general.quantization.description") {
                    w.kv(k, v.clone());
                }
            }
            w.kv("general.file_type", Value::U32(254));
            w.kv(
                "general.quantization.description",
                Value::Str(format!(
                    "bf16 source -> q4_ag128 (min-max affine, 128-element blocks, {} block-quantised \
                     roles copied from {})",
                    opts.quant_names.len(),
                    r.path().display()
                )),
            );
        }
        None => {
            let tok = read_token_tables(dir, hp.vocab)?;
            write_meta(&mut w, &hp, &tok)?;
        }
    }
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
    let stats = Arc::new(Mutex::new(Vec::<QuantStat>::new()));
    let failed: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let jobs = if opts.jobs == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
    } else {
        opts.jobs
    };
    let chunk = opts.rows_per_chunk();
    // The encoder rung, read once for every worker (`Docs/custom-quant-plan.md` §2).
    let stream = StreamCfg {
        chunk,
        clip: opts.encoder.clip_steps(),
        g0_bound: opts.encoder.g0_bound_steps(),
    };
    let specs = Arc::new(specs);
    let main = Arc::new(main);
    let mtp_ckpt = Arc::new(mtp_ckpt);
    std::thread::scope(|sc| {
        for _ in 0..jobs.min(32) {
            let (next, specs, main, mtp_ckpt, dw, timings, failed, worst_err, stats) = (
                next.clone(),
                specs.clone(),
                main.clone(),
                mtp_ckpt.clone(),
                dw.clone(),
                timings.clone(),
                failed.clone(),
                worst_err.clone(),
                stats.clone(),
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
                    // A self-quantizing job streams: it writes its own bytes, chunk by chunk, and
                    // never returns a whole tensor.
                    let out = match &s.job {
                        Job::Quantize { parts } => quantise_stream(
                            parts,
                            &main,
                            mtp_ckpt.as_ref().as_ref(),
                            s,
                            &dw,
                            i,
                            stream,
                        )
                        .map(|st| {
                            let bytes = crate::qtypes::bytes_for_n(crate::qtypes::n_elements(&s.ne), s.ty)
                                .unwrap_or(0);
                            (None, st.worst_err, Some(st), bytes as usize)
                        }),
                        job => do_spec(job, &main, mtp_ckpt.as_ref().as_ref(), s)
                            .map(|(bytes, err)| (Some(bytes), err, None, 0usize)),
                    };
                    match out {
                        Ok((buf, err, stat, streamed)) => {
                            // A streamed job has already written its own bytes; everything else is
                            // one buffer, written whole.
                            let bytes = match buf {
                                Some(b) => {
                                    if let Err(e) = dw.write_at(i, &b) {
                                        *failed.lock().unwrap() = Some(e.to_string());
                                        break;
                                    }
                                    b.len() as u64
                                }
                                None => streamed as u64,
                            };
                            if let Some(st) = stat {
                                stats.lock().unwrap().push(st);
                            }
                            timings.lock().unwrap().push((
                                s.role.clone(),
                                bytes,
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
    let mut quant = std::mem::take(&mut *stats.lock().unwrap());
    quant.sort_by(|a, b| a.name.cmp(&b.name));
    let mut reads: Vec<(String, u64)> = main
        .read_stats()
        .into_iter()
        .map(|(p, b)| (p.display().to_string(), b))
        .collect();
    if let Some(m) = mtp_ckpt.as_ref().as_ref() {
        reads.extend(m.read_stats().into_iter().map(|(p, b)| (p.display().to_string(), b)));
    }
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
            quant,
            reads,
            table,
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
        Job::Quantize { .. } => Err(Error::msg(
            "internal: a self-quantizing job is streamed by `quantise_stream`, never materialised",
        )),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dq::{q4ag_dequant, q4ag_encode, Mat};
    use crate::gguf::Gguf;

    /// A one-shard safetensors directory holding one row-major `[n, k]` BF16 tensor, written by
    /// hand so the test does not depend on any checkpoint being on disk.
    fn write_bf16(dir: &std::path::Path, name: &str, n: usize, k: usize, mut f: impl FnMut(usize, usize) -> f32) {
        std::fs::create_dir_all(dir).unwrap();
        let mut data: Vec<u8> = Vec::with_capacity(n * k * 2);
        for r in 0..n {
            for c in 0..k {
                let bits = f(r, c).to_bits();
                data.push((bits >> 16) as u8); // little-endian bf16 is the high half of the f32
                data.push((bits >> 24) as u8);
            }
        }
        let hdr = format!(
            "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{n},{k}],\"data_offsets\":[0,{}]}}",
            n * k * 2
        );
        let hdr = format!("{{{hdr}}}");
        let mut raw = Vec::new();
        raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        raw.extend_from_slice(hdr.as_bytes());
        raw.extend_from_slice(&data);
        std::fs::write(dir.join("model-00001.safetensors"), raw).unwrap();
    }

    fn spec(ne: [u64; 4]) -> Spec {
        Spec {
            name: "t".into(),
            role: "t".into(),
            ne,
            n_dims: 2,
            ty: ty::Q4_AG128,
            job: Job::Copy { src: String::new(), dtype: String::new() },
        }
    }

    /// What the encoder should have produced, block by block, from the same source rows.
    fn expect_rows(rows: &[Vec<f32>], kblk_perm: &[u32]) -> Vec<u8> {
        let nb = rows[0].len() / Q4AG_BLOCK;
        let mut out = Vec::new();
        for row in rows {
            for b in 0..nb {
                let sb = if kblk_perm.is_empty() { b } else { kblk_perm[b] as usize };
                let mut blk = [0u8; Q4AG_BYTES];
                q4ag_encode(&row[sb * Q4AG_BLOCK..][..Q4AG_BLOCK], &mut blk);
                out.extend_from_slice(&blk);
            }
        }
        out
    }

    fn run(
        dir: &std::path::Path,
        img: &std::path::Path,
        n: usize,
        k: usize,
        row_perm: Vec<u32>,
        kblk_perm: Vec<u32>,
        chunk: usize,
    ) -> Result<Vec<u8>> {
        let ck = Checkpoint::open(dir).unwrap();
        let ne = [k as u64, n as u64, 1, 1];
        let mut w = Writer::create(img, 32).unwrap();
        let idx = w.reserve("t", &ne, 2, ty::Q4_AG128).unwrap();
        w.finish_header().unwrap();
        let dw = w.data_writer().unwrap();
        let parts = [QuantSrc {
            src: "w.weight".into(),
            dtype: "BF16".into(),
            k,
            n,
            row_perm,
            kblk_perm,
        }];
        quantise_stream(&parts, &ck, None, &spec(ne), &dw, idx, StreamCfg { chunk, clip: 0, g0_bound: 1.0 })?;
        drop(dw);
        w.finish().unwrap();
        let g = Gguf::open(img).unwrap();
        Ok(g.tensor_data(g.tensor("t").unwrap()).to_vec())
    }

    #[test]
    fn streaming_encode_reproduces_the_block_by_block_encoder() {
        let base = std::env::temp_dir().join(format!("sn-quant-{}", std::process::id()));
        let (n, k) = (5usize, 512usize); // 4 blocks per row
        let val = |r: usize, c: usize| ((r * 977 + c * 37) % 401) as f32 * 0.11 - 22.0;
        write_bf16(&base, "w.weight", n, k, val);
        // The shard stores bf16, so the truth the encoder sees is the rounded value: comparing
        // against the unrounded f32 would compare the encoder against a different tensor.
        let b16 = |v: f32| f32::from_bits(v.to_bits() & 0xFFFF_0000);
        let rows: Vec<Vec<f32>> =
            (0..n).map(|r| (0..k).map(|c| b16(val(r, c))).collect()).collect();
        let img = base.join("out.gguf");

        // Identity, and a chunk smaller than the tensor: every row must still be written once.
        let got = run(&base, &img, n, k, vec![], vec![], 2).unwrap();
        assert_eq!(got, expect_rows(&rows, &[]), "identity perm");

        // A k-block reorder: destination block b reads source block perm[b].
        let kb = vec![3u32, 1, 0, 2];
        let got = run(&base, &img, n, k, vec![], kb.clone(), 3).unwrap();
        assert_eq!(got, expect_rows(&rows, &kb), "k-block perm");

        // A row reorder: source row r lands at destination row perm[r].
        let rp = vec![2u32, 0, 4, 1, 3];
        let want: Vec<Vec<f32>> = (0..n).map(|d| rows[rp.iter().position(|s| *s as usize == d).unwrap()].clone()).collect();
        let got = run(&base, &img, n, k, rp, vec![], 1).unwrap();
        assert_eq!(got, expect_rows(&want, &[]), "row perm");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn streaming_encode_refuses_a_permutation_that_is_not_a_bijection() {
        let base = std::env::temp_dir().join(format!("sn-quant-bad-{}", std::process::id()));
        let (n, k) = (4usize, 128usize);
        write_bf16(&base, "w.weight", n, k, |r, c| (r + c) as f32 * 0.5);
        let img = base.join("out.gguf");
        // Two source rows onto one destination row.
        let e = run(&base, &img, n, k, vec![0, 0, 2, 3], vec![], 4).unwrap_err().to_string();
        assert!(e.contains("already written"), "{e}");
        // A row nobody writes.
        let e = run(&base, &img, n, k, vec![0, 1, 3, 3], vec![], 4);
        let e = match e {
            Ok(_) => "no error".to_string(),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("already written") || e.contains("never written"), "{e}");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Step E1 must actually be a different encoder. The first clipped image this repository built came
    /// out **byte-identical** to the min-max one: `Encoder::Clip(0)` asked for a grid of zero size and
    /// `quantise_stream` read that as “no search”. Nothing else notices - the contract check, the type
    /// census, the G0 bound all pass for either encoder - so the gate is “the bytes differ”, plus
    /// “a clipped block reports more than half a step and still inside its own bound”.
    #[test]
    fn the_clip_rung_is_not_a_no_op() {
        assert_eq!(Encoder::MinMax.clip_steps(), 0);
        assert_eq!(Encoder::Clip(0).clip_steps(), crate::dq::CLIP_STEPS);
        assert_eq!(Encoder::Clip(4).clip_steps(), 4);
        assert!(Encoder::Clip(0).g0_bound_steps() > Encoder::MinMax.g0_bound_steps());

        let base = std::env::temp_dir().join(format!("sn-quant-clip-{}", std::process::id()));
        let (n, k) = (4usize, 512usize);
        // Inliers spread narrowly with an outlier every 31st element: the shape `Tools/clip-probe.py`
        // measures as gaining on real blocks (median 15 % of the squared error removed).
        write_bf16(&base, "w.weight", n, k, |r, c| {
            // A near-Gaussian block (four uniform terms summed): the shape `Tools/clip-probe.py`
            // measures a 15 % median squared-error gain on. An earlier version of this test used
            // “narrow band plus a few far outliers”, where min-max is already near-optimal - see the
            // matching note in the `dq` clip test.
            let u = |m: usize| {
                (((c * 2654435761 + r * 40503 + m * 7919) % 1009) as f32) / 1009.0 - 0.5
            };
            (u(1) + u(2) + u(3) + u(4)) * 0.6
        });
        let ck = Checkpoint::open(&base).unwrap();
        let ne = [k as u64, n as u64, 1, 1];
        let encode = |clip: usize, g0: f32| {
            let path = base.join(format!("o{clip}.gguf"));
            let mut w = Writer::create(&path, 32).unwrap();
            let idx = w.reserve("t", &ne, 2, ty::Q4_AG128).unwrap();
            w.finish_header().unwrap();
            let dw = w.data_writer().unwrap();
            let st = quantise_stream(
                &[QuantSrc {
                    src: "w.weight".into(),
                    dtype: "BF16".into(),
                    k,
                    n,
                    ..Default::default()
                }],
                &ck,
                None,
                &spec(ne),
                &dw,
                idx,
                StreamCfg {
                    chunk: 4096,
                    clip,
                    g0_bound: g0,
                },
            )
            .unwrap();
            drop(dw);
            w.finish().unwrap();
            (st, std::fs::read(&path).unwrap())
        };
        let (a, ab) = encode(0, Encoder::MinMax.g0_bound_steps());
        let (b, bb) = encode(crate::dq::CLIP_STEPS, Encoder::Clip(0).g0_bound_steps());
        assert_ne!(a.worst_err, 0.0);
        // E0 sits at exactly half a step, always; E1 buys the inliers by moving outliers further.
        assert!(a.worst_steps <= 0.5 + 1e-3, "min-max measured {a:?}");
        assert!(
            b.worst_steps > 0.5 + 1e-3,
            "the clip rung left every block at min-max: {b:?} vs {a:?}"
        );
        assert!(b.within_bound(), "{b:?}");
        assert_eq!(ab.len(), bb.len());
        let diff = ab.iter().zip(&bb).filter(|(x, y)| x != y).count();
        eprintln!("min-max vs clip: {diff} differing bytes of {} (of {} blocks)", ab.len(), a.blocks);
        assert!(diff > 0, "the two encoders wrote the same bytes");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn the_encoder_self_reports_inside_its_own_bound() {
        let base = std::env::temp_dir().join(format!("sn-quant-stat-{}", std::process::id()));
        let (n, k) = (3usize, 256usize);
        write_bf16(&base, "w.weight", n, k, |r, c| ((r * 31 + c) % 61) as f32 - 30.0);
        let ck = Checkpoint::open(&base).unwrap();
        let ne = [k as u64, n as u64, 1, 1];
        let mut w = Writer::create(base.join("o.gguf"), 32).unwrap();
        let idx = w.reserve("t", &ne, 2, ty::Q4_AG128).unwrap();
        w.finish_header().unwrap();
        let dw = w.data_writer().unwrap();
        let st = quantise_stream(
            &[QuantSrc { src: "w.weight".into(), dtype: "BF16".into(), k, n, ..Default::default() }],
            &ck,
            None,
            &spec(ne),
            &dw,
            idx,
            StreamCfg { chunk: 4096, clip: 0, g0_bound: 1.0 },
        )
        .unwrap();
        assert_eq!(st.blocks, (n * k / Q4AG_BLOCK) as u64);
        assert!(st.within_bound(), "{st:?}");
        // Half a step of the tensor's widest block is what a min-max fit cannot beat.
        assert!(st.worst_err <= st.max_scale / 2.0 + 1e-3, "{st:?}");
        // And the bytes on disk dequantise to what the encoder said they would.
        drop(dw);
        w.finish().unwrap();
        let g = Gguf::open(base.join("o.gguf")).unwrap();
        let m = Mat::by_name(&g, "t").unwrap();
        let mut row = vec![0.0f32; k];
        m.dequant_row(0, &mut row);
        let mut blk = [0u8; Q4AG_BYTES];
        let mut want = vec![0.0f32; Q4AG_BLOCK];
        let mut src = vec![0f32; Q4AG_BLOCK];
        for (c, v) in src.iter_mut().enumerate() {
            *v = (c % 61) as f32 - 30.0;
        }
        q4ag_encode(&src, &mut blk);
        q4ag_dequant(&blk, &mut want);
        assert_eq!(row[..Q4AG_BLOCK], want[..], "block 0 of row 0");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn widen_f32_matches_the_byte_at_a_time_widening() {
        let raw: Vec<u8> = (0..64).map(|i| (i * 7) as u8).collect();
        for dt in ["BF16", "F16", "F32"] {
            let mut got = vec![0f32; decode_count(dt, raw.len())];
            widen_f32(dt, &raw, &mut got).unwrap();
            let mut tmp = [0u8; 4];
            for (i, c) in raw.chunks_exact(crate::safetensors::elem_size(dt).unwrap()).enumerate() {
                widen_into(dt, c, &mut tmp);
                assert_eq!(got[i].to_bits(), f32::from_le_bytes(tmp).to_bits(), "{dt} {i}");
            }
        }
    }

    #[test]
    fn the_contract_check_is_two_sided() {
        let want: std::collections::BTreeSet<String> =
            ["a".to_string(), "b".to_string()].into_iter().collect();
        let s = |name: &str, t: u32| Spec {
            name: name.into(),
            role: name.into(),
            ne: [128, 1, 1, 1],
            n_dims: 2,
            ty: t,
            job: Job::Copy { src: String::new(), dtype: String::new() },
        };
        // Exactly the reference's set: fine.
        check_contract(&[s("a", ty::Q4_AG128), s("b", ty::Q4_AG128), s("c", ty::F32)], &want).unwrap();
        // The reference quantises one the manifest does not.
        let e = check_contract(&[s("a", ty::Q4_AG128)], &want).unwrap_err().to_string();
        assert!(e.contains("block-quantises 1 tensor") && e.contains("b"), "{e}");
        // And one it keeps unquantized.
        let e = check_contract(&[s("a", ty::Q4_AG128), s("b", ty::Q4_AG128), s("d", ty::Q4_AG128)], &want)
            .unwrap_err()
            .to_string();
        assert!(e.contains("keeps unquantized") && e.contains("d"), "{e}");
        // No contract stated at all: nothing to check.
        check_contract(&[], &std::collections::BTreeSet::new()).unwrap();
    }

    /// The direction `v_head_perm` writes with, fixed by measuring the reference file against the
    /// bf16 source: destination `i * n_k_heads + g` (tiled) reads source `g * per + i` (grouped).
    #[test]
    fn v_head_permutation_is_tiled_reading_grouped() {
        let hp = crate::plan::Dims { n_k_heads: 16, n_v_heads: 32, d_v: 128, ..Default::default() };
        let p = v_head_perm(&hp, 1);
        assert_eq!(p.len(), 32);
        for (dest, &s) in p.iter().enumerate() {
            let (i, g) = (dest / 16, dest % 16);
            assert_eq!(s as usize, g * 2 + i, "destination {dest}");
        }
        // The tiled order is not the grouped order, and it is not its own inverse either.
        assert!(p.iter().enumerate().any(|(d, s)| *s as usize != d));
        assert_ne!(p, invert(&p));
    }
}
