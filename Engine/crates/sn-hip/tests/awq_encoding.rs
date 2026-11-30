//! The phase C encoding gate (`Docs/awq-plan.md` 12C) as a cargo test.
//!
//! `Tools/awq-kernel-check.py` is the full gate — device vs the engine's scalar oracle vs the HF
//! checkpoint, over every role's representative tensor. This is the half of it that belongs in
//! `cargo test`: `sn_dq_q4_ag`, the one-thread-per-element dequantiser in the kernel image, run over
//! the bytes that reached the device, compared **bit for bit** with `sn-core::dq` on the file's own
//! bytes. There is no arithmetic in that kernel to get wrong, so what it can fail on is exactly the
//! three things a phase D GEMV would otherwise be blamed for: the nibble order, the row stride, and
//! the upload (size + offset) of a type whose super-blocks are 67 bytes and therefore unaligned.
//!
//! Skip convention as in `phase5.rs`: no device, no kernel image, or no converted image prints a
//! reason instead of failing, because the image is a build artefact of `sn convert hf`.

mod common;
use common::images;

use sn_core::gguf::Gguf;
use sn_core::plan::{Hyperparams, Plan};
use sn_hip::gemm;
use sn_hip::kernels::KernelRegistry;
use sn_hip::Substrate;

/// The converted image phase B writes. `SUPERNOVA_AWQ_IMAGE` overrides; without one, this gate has
/// nothing to read and says so.
fn awq_image() -> Option<String> {
    if let Ok(p) = std::env::var("SUPERNOVA_AWQ_IMAGE") {
        return std::path::Path::new(&p).exists().then(|| p.clone());
    }
    sn_core::paths::resolve_file("Engine/target/phase-b/SenseNova-Loop-9B-AWQ.gguf").map(|p| p.to_string_lossy().into_owned())
}

#[test]
fn the_device_reads_q4_ag128_bytes_the_way_the_oracle_does() {
    let imgs = images();
    if imgs.is_empty() {
        eprintln!("skip the encoding gate: no kernel image under Engine/target/hip (run ./Tools/build-kernels.sh)");
        return;
    }
    let Some(path) = awq_image() else {
        eprintln!("skip the encoding gate: no converted image (sn convert hf, or set SUPERNOVA_AWQ_IMAGE)");
        return;
    };
    let sub = match Substrate::open() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skip the encoding gate: no HIP device ({e})");
            return;
        }
    };
    let mut reg = KernelRegistry::new();
    for p in &imgs {
        if let Err(e) = reg.add_image(&sub.dev, p) {
            eprintln!("skip the encoding gate: cannot load {p} ({e})");
            return;
        }
    }
    gemm::register_phase5(&sub.dev, &mut reg).expect("register the phase 5 set");
    let p5 = gemm::Phase5::resolve(&reg).expect("resolve the phase 5 set");

    let g = Gguf::open(&path).expect("open the converted image");
    let plan = Plan::build(Hyperparams::from_gguf(&g).expect("the image's own metadata")).expect("plan");
    let shapes = gemm::model_shapes(&g, &plan).expect("the role table");

    // The gate is per role, so the role table itself is the first assertion: an image that stops
    // resolving a role would otherwise make the coverage claim quietly smaller.
    let missing: Vec<&str> = gemm::MATMUL_ROLES.iter().filter(|r| !shapes.iter().any(|s| s.role == **r)).copied().collect();
    assert!(missing.is_empty(), "the converted image resolves none of: {missing:?}");

    let weight_bytes: usize = shapes.iter().map(|s| s.bytes).sum();
    let mut ws = gemm::upload_shapes(&g, &sub.dev, &shapes, 64 << 20).expect("upload the representatives");
    let rep = gemm::dq_checks(&p5, &g, &mut ws, &shapes, &sub.dev, sub.stream, gemm::DQ_ROWS_DEFAULT).expect("the encoding gate runs");

    // Every value the gate read must match the oracle's 32-bit pattern. `nbad` is the count of
    // patterns that differ, so this is equality, not a tolerance.
    let failing = rep.failing();
    assert!(failing.is_empty(), "{} of {} sampled rows differ from sn_core::dq: {:?}", failing.len(), rep.rows.len(), &failing.iter().take(4).map(|r| (r.tensor.clone(), r.row, r.nbad, r.via)).collect::<Vec<_>>());
    assert_ne!(rep.values(), 0, "nothing was compared");
    let roles = rep.roles();
    assert!(roles.len() >= gemm::MATMUL_ROLES.len(), "the gate covered {} roles, the model resolves {}", roles.len(), gemm::MATMUL_ROLES.len());
    eprintln!(
        "encoding gate: {} rows / {} values over {} roles of {} B of representative weights, all bit-identical to sn_core::dq",
        rep.rows.len(),
        rep.values(),
        roles.len(),
        weight_bytes
    );
}

/// `sample_rows` decides what the gate can see: the ends of a tensor (a wrong `row_bytes` is only
/// visible at the last row) and interior rows (where an off-by-one in the block stepping shows).
#[test]
fn the_sample_list_always_covers_both_ends_and_never_leaves_the_tensor() {
    for n in [1usize, 2, 3, 7, 64, 4096, 248320] {
        for want in [1usize, 2, 4, 6, 40] {
            let v = gemm::sample_rows(n, want);
            assert!(!v.is_empty(), "{n} rows, want {want}: nothing sampled");
            assert!(v.iter().all(|&r| r < n), "{n}/{want}: {v:?} leaves the tensor");
            assert!(v.windows(2).all(|w| w[0] < w[1]), "{n}/{want}: {v:?} is not sorted and unique");
            assert!(v.len() <= want.max(1), "{n}/{want}: {v:?} asks for more than {want}");
            assert_eq!(v[0], 0, "{n}/{want}: the first row is always in scope");
            if want >= 2 {
                assert_eq!(*v.last().unwrap(), n - 1, "{n}/{want}: the last row is the one a wrong row_bytes shows");
            }
        }
    }
    // A wider `--rows` buys real coverage, and the ends are never dropped to pay for it.
    let v = gemm::sample_rows(12288, 6);
    assert!(v.contains(&12286) && v.contains(&6144), "{v:?}");
    assert_eq!(v.len(), 6, "{v:?}");
    let wide = gemm::sample_rows(12288, 24);
    assert_eq!(wide.len(), 24, "{wide:?}");
    assert_eq!(wide[0], 0);
    assert_eq!(*wide.last().unwrap(), 12287);
    assert!((wide[1]..wide[22]).all(|r| r > 0 && r < 12287));
}
