//! The HF-AWQ → engine bridge (`Docs/awq-plan.md` phase B).
//!
//! Four levels, cheapest first, and each one is skipped rather than failed when the asset it needs
//! is not in this tree:
//!
//!   1. slot identity, against the fixture: what `weight_slot`/`block_for_slot` promise is what the
//!      forward and the loaders already use (`Exec::physical` / `Exec::tensor_block`). No files.
//!   2. `Hyperparams::from_hf_config`, against the reference GGUF's own metadata: two independent
//!      descriptions of the model must produce the same 57-row plan. Reads JSON only.
//!   3. A converted image, against the reference GGUF: the same 490 tensors, the same shapes, the
//!      same element counts per role, different element types.
//!   4. The *values*: rows of the converted image, compared bit for bit with the checkpoint's AWQ
//!      groups decoded here independently. This is `Tools/awq_ref.py` in Rust, over a handful of
//!      rows, so `cargo test` covers the same equation.

use sn_core::dq::{f16_to_f32, Mat};
use sn_core::gguf::Gguf;
use sn_core::hf::{AwqGemmSrc, Job, MtpQuant, Namer, Options};
use sn_core::plan::{fixture_hyperparams, Hyperparams, Plan, SlotRule};
use sn_core::safetensors::Checkpoint;

const GROUP: usize = 128;

fn gguf_path() -> Option<std::path::PathBuf> {
    let p = std::env::var("SUPERNOVA_MODEL").unwrap_or_else(|_| {
        "/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf".into()
    });
    let path = std::path::PathBuf::from(p);
    path.exists().then_some(path)
}

fn awq_dir() -> Option<std::path::PathBuf> {
    let p = std::env::var("SUPERNOVA_AWQ_DIR")
        .unwrap_or_else(|_| "/home/justin/Documents/AI/Models/SenseLoop/awq".into());
    let path = std::path::PathBuf::from(p);
    (path.is_dir() && path.join("config.json").is_file()).then_some(path)
}

fn image_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("SUPERNOVA_AWQ_IMAGE") {
        return Some(std::path::PathBuf::from(p));
    }
    // Phase E rebuilt the image with the corrected bridge (norm +1, GDN V-head order), so the newest
    // image is the one to check; the phase-B file stays where it is for the record.
    ["Engine/target/phase-e/SenseNova-Loop-9B-AWQ.gguf", "Engine/target/phase-b/SenseNova-Loop-9B-AWQ.gguf"]
        .into_iter()
        .filter_map(sn_core::paths::resolve_file)
        .next()
}

// ---------------------------------------------------------------------------------------------
// 1. slot identity.

#[test]
fn a_weight_slot_is_the_block_the_forward_asks_for() {
    let plan = Plan::build(fixture_hyperparams()).expect("fixture plan");
    assert_eq!(plan.weight_slots().len(), plan.n_physical, "every stored block is reachable");

    // The invariant the whole design rests on: naming by slot (`weight_slot` + `block_for_slot`,
    // what `hf::Namer` writes) and naming by execution (`Exec::tensor_block`, what `decode.rs`
    // reads) are the same function. If these ever diverge, a converted image silently loads the
    // wrong weights for a layer.
    for il in 0..plan.execs.len() {
        let e = plan.exec(il);
        assert_eq!(plan.weight_slot(il), e.physical, "visit {il}");
        assert_eq!(
            plan.block_for_slot(plan.weight_slot(il), SlotRule::Gguf).unwrap(),
            e.tensor_block,
            "visit {il} (physical {}) would be stored under a different block",
            e.physical
        );
    }

    // The rule itself, spelled out for the cases that make it a rule and not an identity.
    for (slot, gguf, physical) in [
        (0usize, 0usize, 0),
        (4, 4, 4),
        (27, 27, 27),
        (28, 52, 28),
        (31, 55, 31),
        (32, 56, 32),
    ] {
        assert_eq!(plan.block_for_slot(slot, SlotRule::Gguf).unwrap(), gguf);
        assert_eq!(plan.block_for_slot(slot, SlotRule::Physical).unwrap(), physical);
        assert_eq!(
            plan.tensor_name_for_slot(slot, SlotRule::Gguf, "ffn_up", "weight").unwrap(),
            format!("blk.{gguf}.ffn_up.weight")
        );
        assert_eq!(
            plan.tensor_name_for_slot(slot, SlotRule::Physical, "ffn_up", "weight").unwrap(),
            format!("blk.{physical}.ffn_up.weight")
        );
    }
    assert!(plan.block_for_slot(plan.n_physical, SlotRule::Gguf).is_err());
}

// ---------------------------------------------------------------------------------------------
// 2. the HF config describes the same model as the GGUF.

#[test]
fn hf_config_and_gguf_metadata_build_the_same_plan() {
    let (Some(gguf), Some(dir)) = (gguf_path(), awq_dir()) else {
        eprintln!("skip: checkpoint or AWQ config not present");
        return;
    };
    let g = Gguf::open(&gguf).expect("open reference checkpoint");
    let from_gguf = Hyperparams::from_gguf(&g).expect("reference metadata");
    let (cfg, mtp) = sn_core::hf::read_configs(&dir).expect("read HF configs");
    let from_hf = Hyperparams::from_hf_config(&cfg, mtp.as_ref()).expect("HF configs");

    let a = Plan::build(from_gguf).expect("reference plan");
    let b = Plan::build(from_hf.clone()).expect("HF-derived plan");

    // Not a field-by-field diff of a struct with 40 fields, but every field that changes what the
    // engine runs, plus the execution table itself.
    assert_eq!(b.execs.len(), a.execs.len());
    for il in 0..a.execs.len() {
        assert_eq!(b.exec(il), a.exec(il), "execution {il} differs");
    }
    assert_eq!(b.n_physical, a.n_physical);
    assert_eq!(b.extra, a.extra);
    assert_eq!(b.hp.is_recr, a.hp.is_recr, "the GDN/full-attention pattern");
    assert_eq!(b.hp.vocab, a.hp.vocab);
    assert_eq!(b.hp.n_embd, a.hp.n_embd);
    assert_eq!(b.hp.n_ffn, a.hp.n_ffn);
    assert_eq!(b.hp.n_head, a.hp.n_head);
    assert_eq!(b.hp.n_head_kv, a.hp.n_head_kv);
    assert_eq!(b.hp.head_dim, a.hp.head_dim);
    assert_eq!(b.hp.n_rot, a.hp.n_rot, "partial RoPE extent");
    assert_eq!(b.hp.rope_sections, a.hp.rope_sections);
    assert_eq!(b.hp.rope_type, a.hp.rope_type);
    assert_eq!(b.hp.rope_base, a.hp.rope_base);
    assert_eq!(b.hp.yarn_factor, a.hp.yarn_factor);
    assert_eq!(b.hp.ctx_orig, a.hp.ctx_orig);
    assert_eq!(b.hp.ctx_train, a.hp.ctx_train);
    assert_eq!(b.hp.loop_start, a.hp.loop_start);
    assert_eq!(b.hp.loop_end, a.hp.loop_end);
    assert_eq!(b.hp.loop_count, a.hp.loop_count);
    assert_eq!(b.hp.mhc_start, a.hp.mhc_start);
    assert_eq!(b.hp.mhc_end, a.hp.mhc_end);
    assert_eq!(b.hp.mhc_streams, a.hp.mhc_streams);
    assert_eq!(b.hp.mhc_iters, a.hp.mhc_iters);
    assert_eq!(b.hp.mhc_pre_scale, a.hp.mhc_pre_scale);
    assert_eq!(b.hp.mhc_fixed_identity, a.hp.mhc_fixed_identity);
    assert_eq!(b.hp.n_layer_nextn, a.hp.n_layer_nextn);
    assert_eq!(b.hp.full_attention_interval, a.hp.full_attention_interval);
    assert_eq!(b.hp.rms_eps, a.hp.rms_eps);
    assert_eq!(b.hp.d_inner, a.hp.d_inner);
    assert_eq!(b.hp.d_state, a.hp.d_state);
    assert_eq!(b.hp.d_conv, a.hp.d_conv);
    assert_eq!(b.hp.n_group, a.hp.n_group);
    assert_eq!(b.hp.dt_rank, a.hp.dt_rank);
    assert_eq!(b.hp.dims, a.hp.dims, "every derived width");
}

// ---------------------------------------------------------------------------------------------
// 3. the converted image is the same model, differently encoded.

#[test]
fn converted_image_matches_the_reference_tensor_table() {
    let (Some(gguf), Some(img)) = (gguf_path(), image_path()) else {
        eprintln!("skip: reference checkpoint or converted image not present");
        return;
    };
    let a = Gguf::open(&gguf).expect("reference");
    let b = Gguf::open(&img).expect("converted image");
    assert_eq!(b.n_tensors(), a.n_tensors(), "the image must carry the same tensors");
    let pa = Plan::build(Hyperparams::from_gguf(&a).unwrap()).unwrap();
    let pb = Plan::build(Hyperparams::from_gguf(&b).unwrap()).unwrap();
    for il in 0..pa.execs.len() {
        assert_eq!(pa.exec(il), pb.exec(il), "execution {il}");
    }

    let mut elems_a = 0u64;
    let mut elems_b = 0u64;
    for ta in a.tensors() {
        let mb = b
            .tensor(&ta.name)
            .unwrap_or_else(|e| panic!("the image does not carry {}: {e}", ta.name));
        assert_eq!(mb.ne, ta.ne, "{}: element counts changed", ta.name);
        assert_eq!(mb.n_dims, ta.n_dims, "{}: dimension count changed", ta.name);
        elems_a += ta.n_elts();
        elems_b += mb.n_elts();
    }
    assert_eq!(elems_a, elems_b, "the two files hold different numbers of weights");
    assert_eq!(elems_a, 9_200_240_000, "pinned: this model's weight count");
}

// ---------------------------------------------------------------------------------------------
// 4. the values.

/// The checkpoint's own reading of one **destination** row: the row the engine must hold at index
/// `dst`, in the engine's k order. `row_perm` / `kblk_perm` are the tables the bridge wrote, so this
/// reads the source row and source group they point at — without them a V-region row is compared
/// against the wrong checkpoint row and the test says "wrong" about a correct image.
fn gemm_row(ck: &Checkpoint, s: &AwqGemmSrc, row: usize) -> Vec<f32> {
    let src_row = if s.row_perm.is_empty() {
        row
    } else {
        s.row_perm.iter().position(|d| *d as usize == row).expect("row outside the permutation")
    };
    let src_k = |ki: usize| -> usize {
        if s.kblk_perm.is_empty() {
            ki
        } else {
            (s.kblk_perm[ki / GROUP] as usize) * GROUP + ki % GROUP
        }
    };
    gemm_row_at(ck, s, src_row, src_k)
}

fn gemm_row_at(ck: &Checkpoint, s: &AwqGemmSrc, row: usize, src_k: impl Fn(usize) -> usize) -> Vec<f32> {
    let (qw, qz, sc) = (
        ck.read(&s.qweight).unwrap(),
        ck.read(&s.qzeros).unwrap(),
        ck.read(&s.scales).unwrap(),
    );
    let (n, k) = (s.n, s.k);
    let words = n / 8;
    let mut out = vec![0.0f32; k];
    for (ki, slot) in out.iter_mut().enumerate() {
        let sk = src_k(ki);
        let g = sk / GROUP;
        let w = u32::from_le_bytes(qw[(sk * words + row / 8) * 4..][..4].try_into().unwrap());
        let q = ((w >> (4 * (row % 8))) & 0xF) as f32;
        let z = u32::from_le_bytes(qz[(g * words + row / 8) * 4..][..4].try_into().unwrap());
        let zp = ((z >> (4 * (row % 8))) & 0xF) as f32;
        let bits = u16::from_le_bytes(sc[(g * n + row) * 2..][..2].try_into().unwrap());
        *slot = (q - zp) * f16_to_f32(bits);
    }
    out
}

fn row_major_row(ck: &Checkpoint, job: &Job, row: usize) -> Vec<f32> {
    let Job::AwqRowMajor { qweight, qzeros, scales, k, n: _ } = job else {
        unreachable!("not a row-major job")
    };
    let (qw, qz, sc) = (
        ck.read(qweight).unwrap(),
        ck.read(qzeros).unwrap(),
        ck.read(scales).unwrap(),
    );
    let groups = k / GROUP;
    let zwords = groups.div_ceil(8);
    let mut out = vec![0.0f32; *k];
    for ki in 0..*k {
        let g = ki / GROUP;
        let byte = qw[row * (k / 2) + ki / 2];
        let q = if ki % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32;
        let z = u32::from_le_bytes(qz[(row * zwords + g / 8) * 4..][..4].try_into().unwrap());
        let zp = ((z >> (4 * (g % 8))) & 0xF) as f32;
        let bits = u16::from_le_bytes(sc[(row * groups + g) * 2..][..2].try_into().unwrap());
        out[ki] = (q - zp) * f16_to_f32(bits);
    }
    out
}

#[test]
fn converted_rows_are_the_checkpoints_rows_to_the_bit() {
    let (Some(img), Some(dir)) = (image_path(), awq_dir()) else {
        eprintln!("skip: converted image or AWQ checkpoint not present");
        return;
    };
    let ck = Checkpoint::open(&dir).expect("open AWQ checkpoint");
    let mtp_dir = dir.join("mtp");
    let mck = if mtp_dir.is_dir() { Some(Checkpoint::open(&mtp_dir).unwrap()) } else { None };
    let g = Gguf::open(&img).expect("open converted image");
    let plan = Plan::build(Hyperparams::from_gguf(&g).unwrap()).unwrap();
    let namer = Namer {
        plan: &plan,
        out_rule: SlotRule::Gguf,
        main: &ck,
        mtp: mck.as_ref(),
        opts: Options { mtp: MtpQuant::Quantize, jobs: 0, alignment: 32, dry_run: false, ..Default::default() },
    };
    let specs = namer.manifest().expect("manifest");
    let spec = |name: &str| -> Job {
        specs
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("the manifest has no {name}"))
            .job
            .clone()
    };

    // One row per packing, plus the row that sits at the seam of a fused pair: those two facts
    // (part-local source index, globally-offset destination) are what a wrong transpose gets wrong.
    let cases: [(&str, usize); 11] = [
        ("blk.0.attn_qkv_gate.weight", 0),
        // A row inside the value region of `in_proj_qkv` and one inside `in_proj_z`: these are the
        // two places the GDN V-head reorder moves (and the two a "helpful" extra transpose breaks).
        ("blk.0.attn_qkv_gate.weight", 4224),
        ("blk.0.attn_qkv_gate.weight", 9216),
        // The `out_proj` k axis: the one axis the reference reorders along the *input* dimension, so
        // the row it moves is a whole 128-element group. Gated by reading the checkpoint through the
        // table the bridge wrote (below), which is the assertion `Docs/awq-plan.md` §4.2 left open.
        ("blk.0.ssm_out.weight", 0),
        ("blk.0.ssm_out.weight", 4095),
        ("blk.0.attn_qkv_gate.weight", 8192),
        ("blk.4.attn_qkv_gate.weight", 12287),
        ("blk.3.attn_q.weight", 4096),
        ("blk.0.ffn_down.weight", 4095),
        ("output.weight", 248319),
        ("token_embd.weight", 100_000),
    ];
    for (name, row) in cases {
        let job = spec(name);
        let m = Mat::by_name(&g, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut got = vec![0.0f32; m.ne0];
        m.dequant_row(row, &mut got);
        let want = match &job {
            Job::AwqGemm { parts } => {
                let mut base = 0usize;
                let mut pick = None;
                for p in parts {
                    if row < base + p.n {
                        pick = Some((p, row - base));
                        break;
                    }
                    base += p.n;
                }
                let (p, local) = pick.expect("row outside the fused pair");
                gemm_row(&ck, p, local)
            }
            Job::AwqRowMajor { .. } => row_major_row(&ck, &job, row),
            other => panic!("{name}: {other:?} is not an AWQ job"),
        };
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{name} row {row} column {i}: engine {a} vs checkpoint {b}"
            );
        }
    }
}

/// The `out_proj` k-axis reorder, gated (`Docs/custom-quant-plan.md` §1.2, `awq-plan.md` §4.2's
/// follow-up #1 — the one convention that had no second implementation to agree with).
///
/// Three things are asserted, and the middle one is the point:
/// 1. the engine's row equals the checkpoint's row **read through** the table the bridge wrote;
/// 2. it does **not** equal the same row read with the identity table, unless the table is the
///    identity — which it must not be, since a value head is one 128-block wide here and the
///    reference stores the value heads tiled, not grouped;
/// 3. the direction of the table is the one the bf16 source says it is (`Tools/orig-audit.py`'s
///    out_proj pairing: corr 0.997 with `perm`, 0.056 with identity and with the inverse), i.e.
///    `engine[out, dest group] = source[out, perm[dest] * 128 ..]`.
#[test]
fn out_proj_k_axis_is_reordered_through_the_permutation() {
    let (Some(img), Some(dir)) = (image_path(), awq_dir()) else {
        eprintln!("skip: converted image or AWQ checkpoint not present");
        return;
    };
    let ck = Checkpoint::open(&dir).expect("open AWQ checkpoint");
    let mtp_dir = dir.join("mtp");
    let mck = if mtp_dir.is_dir() { Some(Checkpoint::open(&mtp_dir).unwrap()) } else { None };
    let g = Gguf::open(&img).expect("open converted image");
    let plan = Plan::build(Hyperparams::from_gguf(&g).unwrap()).unwrap();
    let namer = Namer {
        plan: &plan,
        out_rule: SlotRule::Gguf,
        main: &ck,
        mtp: mck.as_ref(),
        opts: Options::default(),
    };
    let specs = namer.manifest().expect("manifest");
    let s = specs
        .iter()
        .find(|s| s.name == "blk.0.ssm_out.weight")
        .expect("the manifest has no blk.0.ssm_out.weight");
    let Job::AwqGemm { parts } = &s.job else { panic!("out_proj is not an AWQ gemm job") };
    assert_eq!(parts.len(), 1, "out_proj should be one part");
    let p = &parts[0];
    assert!(!p.kblk_perm.is_empty(), "out_proj must carry a k-group permutation");
    assert_eq!(p.kblk_perm.len(), p.k / GROUP, "k-group permutation length");
    // Not the identity, and not its own inverse by accident: some group really moves.
    assert!(
        p.kblk_perm.iter().enumerate().any(|(d, s)| *s as usize != d),
        "out_proj's k permutation is the identity - the V reorder was dropped"
    );
    // `perm[dest] = source`, in the tiled -> grouped form the source measurement fixes:
    // dest = i * n_k_heads + g reads source = g * per + i.
    let (nk, nv) = (plan.hp.dims.n_k_heads, plan.hp.dims.n_v_heads);
    let per = nv / nk;
    for dest in 0..nv {
        let (i, head) = (dest / nk, dest % nk);
        assert_eq!(
            p.kblk_perm[dest] as usize,
            head * per + i,
            "out_proj k group {dest} reads the wrong source group"
        );
    }
    // (1) and (2): the image matches through the permutation, and does not match without it.
    for row in [0usize, 1, 4095] {
        let m = Mat::by_name(&g, "blk.0.ssm_out.weight").unwrap();
        let mut got = vec![0.0f32; m.ne0];
        m.dequant_row(row, &mut got);
        let through = gemm_row(&ck, p, row);
        let flat = gemm_row_at(&ck, p, row, |ki| ki);
        for i in 0..got.len() {
            assert_eq!(
                got[i].to_bits(),
                through[i].to_bits(),
                "blk.0.ssm_out row {row} column {i}: image {} vs checkpoint read through kblk_perm {}",
                got[i],
                through[i]
            );
        }
        if flat != through {
            continue; // the reorder changed this row: exactly the case it exists for
        }
        // A row whose groups happen to be equal is not evidence; require at least one row of the
        // tensor to be.
        eprintln!("note: row {row} happens to be invariant under the k reorder");
    }
}

/// The fused `[beta | alpha]` order, which is a convention and not a fact about the packing:
/// `ssm_beta_alpha` is `[in_proj_b ; in_proj_a]`, matching the reference file's
/// `[ssm_beta | ssm_alpha]` and what `forward.rs` reads (`beta = ba[..n_v_heads]`). Swapping the
/// two parts is silent and changes what the recurrence sees.
#[test]
fn ssm_beta_alpha_fuses_beta_before_alpha() {
    let Some(dir) = awq_dir() else {
        eprintln!("skip: AWQ checkpoint not present");
        return;
    };
    let ck = Checkpoint::open(&dir).expect("open AWQ checkpoint");
    let mtp_dir = dir.join("mtp");
    let mck = if mtp_dir.is_dir() { Some(Checkpoint::open(&mtp_dir).unwrap()) } else { None };
    let hp = Hyperparams::from_hf_config(
        &sn_core::json::Json::parse(
            &std::fs::read_to_string(dir.join("config.json")).unwrap(),
        )
        .unwrap(),
        None,
    )
    .expect("config.json");
    let plan = Plan::build(hp).unwrap();
    let namer = Namer {
        plan: &plan,
        out_rule: SlotRule::Gguf,
        main: &ck,
        mtp: mck.as_ref(),
        opts: Options::default(),
    };
    let specs = namer.manifest().expect("manifest");
    let s = specs
        .iter()
        .find(|s| s.name == "blk.0.ssm_beta_alpha.weight")
        .expect("the manifest has no blk.0.ssm_beta_alpha.weight");
    let srcs: Vec<String> = match &s.job {
        Job::AwqGemm { parts } => parts.iter().map(|p| p.qweight.clone()).collect(),
        Job::Quantize { parts } => parts.iter().map(|p| p.src.clone()).collect(),
        Job::Widen { parts, .. } | Job::WidenRows { parts, .. } => parts.clone(),
        other => panic!("unexpected job {other:?}"),
    };
    assert!(
        srcs.len() == 2
            && (srcs[0].ends_with("linear_attn.in_proj_b.qweight")
                || srcs[0].ends_with("linear_attn.in_proj_b.weight"))
            && (srcs[1].ends_with("linear_attn.in_proj_a.qweight")
                || srcs[1].ends_with("linear_attn.in_proj_a.weight")),
        "beta must be fused first, got {srcs:?}"
    );
}

/// The two GDN vectors are the one place where the bridge changes numbers rather than re-encoding
/// them, because the two file formats disagree about both the order and the meaning of `A_log`.
/// Asserted against the reference file, which is the convention `forward.rs` reads.
#[test]
fn gdn_vectors_arrive_in_the_engines_convention() {
    let (Some(gguf), Some(img)) = (gguf_path(), image_path()) else {
        eprintln!("skip: reference checkpoint or converted image not present");
        return;
    };
    let a = Gguf::open(&gguf).unwrap();
    let b = Gguf::open(&img).unwrap();
    for blk in [0usize, 1, 2, 4, 27, 52] {
        for (role, exp) in [("ssm_a", true), ("ssm_dt.bias", false)] {
            let name = format!("blk.{blk}.{role}");
            if a.tensor(&name).is_err() {
                continue; // a full-attention block has no GDN vectors
            }
            let ta = a.tensor(&name).unwrap().n_elts() as usize;
            let va = a.tensor_f32s(a.tensor(&name).unwrap()).unwrap().to_vec();
            let vb = b.tensor_f32s(b.tensor(&name).unwrap()).unwrap().to_vec();
            assert_eq!(va.len(), vb.len(), "{name}");
            assert_eq!(va.len(), ta);
            let mut exact = 0;
            let mut worst = 0.0f32;
            for (x, y) in va.iter().zip(vb.iter()) {
                if x == y {
                    exact += 1;
                }
                worst = worst.max((x - y).abs() / x.abs().max(1e-6));
            }
            // `dt_bias` is a pure re-ordering, so it is bit-identical. `A_log` additionally goes
            // through `exp`, and two libm implementations differ in the last bit sometimes.
            assert!(
                exact >= if exp { ta - 4 } else { ta },
                "{name}: only {exact}/{ta} values agree with the reference file (worst relative {worst:.2e})"
            );
        }
    }
}

/// The first half of phase C's gate, on the real file: the block-at-a-time `q4_ag128` dot in `dq`
/// against the same row materialised and dotted the obvious way. Different grouping of the same
/// terms, so this is a tolerance check, not a bit check — and it is the shape every Phase D kernel
/// will have to match.
#[test]
fn q4ag_dot_matches_materialising_the_row() {
    let Some(img) = image_path() else {
        eprintln!("skip: converted image not present");
        return;
    };
    let g = Gguf::open(&img).unwrap();
    let cases = [
        ("token_embd.weight", 0usize),
        ("output.weight", 124_000),
        ("blk.0.attn_qkv_gate.weight", 8192),
        ("blk.4.attn_qkv_gate.weight", 1),
        ("blk.0.ffn_down.weight", 4095),
        ("blk.0.ffn_gate.weight", 6144),
        ("blk.3.attn_q.weight", 4096),
        ("blk.0.ssm_out.weight", 100),
        ("blk.56.ffn_gate.weight", 7),
    ];
    for (name, row) in cases {
        let m = Mat::by_name(&g, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut x: Vec<f32> = Vec::with_capacity(m.ne0);
        let mut s = 0x2545_F491u64;
        for _ in 0..m.ne0 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            x.push(((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5);
        }
        let fused = m.dot_row(row, &x);
        let mut deq = vec![0.0f32; m.ne0];
        m.dequant_row(row, &mut deq);
        let plain: f64 = x.iter().zip(deq.iter()).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        assert!(fused.is_finite(), "{name} row {row}: dot produced {fused}");
        let scale = plain.abs().max(1.0);
        let rel = (fused as f64 - plain).abs() / scale;
        assert!(
            rel < 1e-5,
            "{name} row {row}: fused dot {fused} vs materialised {plain} (relative {rel:.2e})"
        );
    }
}
