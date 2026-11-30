//! The phase D kernel gate (`Docs/awq-plan.md` 12D) as a cargo test.
//!
//! The full gate is `sn gpu gemm --model <image> --rows 1,2,4,8` — 138 checks over every role the
//! image resolves, plus the GEMV/GEMM sweep tables, minutes of scalar-oracle work. What belongs in
//! `cargo test` is the fast part of the same claim: on an AWQ image, the `q4_ag128` GEMV, its
//! norm-folded form, the tiled GEMM, the `ffn_gate`+`ffn_up` pair and the multi-row GEMVs all agree
//! with `sn-core::dq` on the model's own bytes, and the row GEMVs agree **bit for bit** with the
//! single-row GEMV. Two of those claims are the ones phase D actually broke in development: the
//! `+ norm folded` path (a factor applied to the accumulator instead of to the block's term came out
//! at NMSE ~1e1) and the row GEMV's bit-identity (the two entry points share source, and the
//! compiler contracted one of them differently — 2e-7, invisible to the 1e-4 gate).
//!
//! It also asserts the thing that hid the missing coverage the first time: `rows_checks` must reach
//! the `q4_ag128` shapes. `gemm::rows_checks` used to walk a literal list of the GGUF's three
//! element types, so `--rows 1,2,4,8` on this image reported "0 failing" without launching
//! `sn_gemv_q4_ag_rows` once.
//!
//! Skip convention as in `awq_encoding.rs` / `phase5.rs`: no device, no kernel image, or no converted
//! image prints a reason instead of failing, because the image is an artefact of `sn convert hf`.

mod common;
use common::images;

use sn_core::gguf::Gguf;
use sn_core::plan::{Hyperparams, Plan};
use sn_hip::gemm;
use sn_hip::kernels::KernelRegistry;
use sn_hip::Substrate;

fn awq_image() -> Option<String> {
    if let Ok(p) = std::env::var("SUPERNOVA_AWQ_IMAGE") {
        return std::path::Path::new(&p).exists().then(|| p.clone());
    }
    sn_core::paths::resolve_file("Engine/target/phase-b/SenseNova-Loop-9B-AWQ.gguf")
        .map(|p| p.to_string_lossy().into_owned())
}

#[test]
fn the_q4_ag128_kernels_agree_with_the_oracle_and_with_themselves() {
    let imgs = images();
    if imgs.is_empty() {
        eprintln!("skip the kernel gate: no kernel image under Engine/target/hip (run ./Tools/build-kernels.sh)");
        return;
    }
    let Some(path) = awq_image() else {
        eprintln!("skip the kernel gate: no converted image (sn convert hf, or set SUPERNOVA_AWQ_IMAGE)");
        return;
    };
    let sub = match Substrate::open() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skip the kernel gate: no HIP device ({e})");
            return;
        }
    };
    let mut reg = KernelRegistry::new();
    for p in &imgs {
        if let Err(e) = reg.add_image(&sub.dev, p) {
            eprintln!("skip the kernel gate: cannot load {p} ({e})");
            return;
        }
    }
    // `Phase5::resolve` is itself a gate: it refuses a registry with no `gemv_q4_ag128` in it, which
    // is the same name the decode and chunk builders derive from the tensor's element type.
    gemm::register_phase5(&sub.dev, &mut reg).expect("register the phase 5 set");
    let p5 = gemm::Phase5::resolve(&reg).expect("resolve the phase 5 set");
    for d in [sn_hip::kernels::DType::Q4Ag] {
        for what in ["gemv", "gemv pair", "gemv rows", "gemm"] {
            let k = match what {
                "gemv" => p5.gemv_for(d),
                "gemv pair" => p5.gemv_pair_for(d),
                "gemv rows" => p5.gemv_rows_for(d),
                _ => p5.gemm_for(d),
            };
            assert!(k.is_ok(), "no {what} kernel for {d}: {}", k.err().unwrap());
        }
    }

    let g = Gguf::open(&path).expect("open the converted image");
    let plan = Plan::build(Hyperparams::from_gguf(&g).expect("the image's own metadata")).expect("plan");
    let all = gemm::model_shapes(&g, &plan).expect("the role table");

    // A subset, deliberately: the phase D gate's job here is to be fast enough to run on every
    // commit. The wide FFN shape is the one that exercises the 8-block-per-wavefront walk end to
    // end, and the draft block's copy of it is the bytes the MTP program actually reads.
    let shapes: Vec<gemm::Shape> = all
        .iter()
        .filter(|s| s.type_name == "q4_ag128" && s.role.ends_with("N.ffn_down.weight"))
        .cloned()
        .collect();
    assert_eq!(shapes.len(), 2, "expected the trunk and the draft-block copy of one q4_ag128 role, got {:?}", shapes.iter().map(|s| s.tensor.clone()).collect::<Vec<_>>());

    let mut ws = gemm::upload_shapes(&g, &sub.dev, &shapes, 64 << 20).expect("upload the representatives");
    let d1 = reg.find("dbg_q4k_lane", &[], sn_hip::kernels::DType::Any).cloned();
    let d2 = reg.find("dbg_args", &[], sn_hip::kernels::DType::Any).cloned();
    let mut checks =
        gemm::gemm_checks(&p5, &g, &mut ws, &shapes, &plan, &sub.dev, sub.stream, d1.as_ref(), d2.as_ref())
            .expect("the gemv / gemm checks run");
    checks.extend(
        gemm::rows_checks(&p5, &g, &mut ws, &shapes, &plan, &sub.dev, sub.stream, &[1, 2, 4, 8])
            .expect("the row gemv checks run"),
    );

    let bad: Vec<&sn_hip::check::Check> = checks.iter().filter(|c| !c.ok()).collect();
    assert!(bad.is_empty(), "{} of {} checks fail: {:?}", bad.len(), checks.len(), bad.iter().take(4).map(|c| (c.name.clone(), c.nmse, c.max_abs)).collect::<Vec<_>>());
    assert!(checks.len() >= 4 + 3 * shapes.len() * 2, "the gate ran {} checks, fewer than the shapes it selected imply", checks.len());
    let rows = checks.iter().filter(|c| c.name.contains("rows q4_ag128")).count();
    assert!(rows >= shapes.len() * 4 * 2, "the row GEMV checks reached {} q4_ag128 rows; the shapes imply {}", rows, shapes.len() * 4 * 2);
    let folded = checks.iter().filter(|c| c.name.contains("norm folded")).count();
    assert_eq!(folded, shapes.len(), "the norm-folded path was not exercised for every shape");
    eprintln!(
        "q4_ag128 kernel gate: {} checks, 0 failing ({} row-GEMV rows over T=1,2,4,8, {} norm-folded, {} tiled-GEMM rows)",
        checks.len(),
        rows,
        folded,
        checks.iter().filter(|c| c.name.contains("gemm ")).count()
    );
}
