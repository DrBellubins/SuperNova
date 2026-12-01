//! `sn convert splice` — build an image that takes some roles' tensors out of a *different* GGUF.
//!
//! AWQ phase F.0 of `Docs/awq-plan.md`. The question phase E left open is a *weight value* question
//! ("is this checkpoint the same model, or did my bridge put the numbers in the wrong order?"), and the
//! only instrument that answers it is a controlled swap: hold everything from one file, take one family
//! of roles from another, and score the result. Doing that by hand in Python meant re-implementing a
//! GGUF writer badly; doing it here keeps the alignment rules, the private element types and the
//! reader's offset computation in one place, and the output is a normal image that every existing gate
//! (`--verify-sweep`, `sn score`, `sn run --ref-tokens`, the GPU checks) runs against unchanged.
//!
//! The swap is deliberately dumb: same name, same element count, bytes and type from the other file,
//! everything else (metadata, tensor order, every other tensor) from the base. Anything subtler — a
//! dequantise-and-refold, a scale match — would put the hypothesis being tested inside the instrument.

use std::path::Path;

use crate::gguf::{Gguf, Writer};
use crate::{require, Error, Result};

/// Name pattern matching: `*` any run, `?` one character. Names have no path separators, so there is
/// nothing else to know. Deliberately not regexes — these are typed into a shell.
pub fn matches(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    // Backtracking-free two-pointer glob: `star` remembers the last `*` and how far the name got.
    let (mut i, mut j, mut star, mut mark) = (0usize, 0usize, None, 0usize);
    while j < n.len() {
        if i < p.len() && (p[i] == '?' || p[i] == n[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star = Some(i);
            mark = j;
            i += 1;
        } else if let Some(s) = star {
            i = s + 1;
            mark += 1;
            j = mark;
        } else {
            return false;
        }
    }
    p[i..].iter().all(|c| *c == '*')
}

/// Options for [`requant`].
#[derive(Default)]
pub struct Options<'a> {
    /// Name patterns to re-encode.
    pub patterns: &'a [String],
    /// Patterns to leave alone even when `patterns` matches — the mixed-encoding knob, e.g. keep
    /// `q6_k` on the roles where 4.19 bpw costs too much coherence.
    pub keep: &'a [String],
    /// Sweep mode: touch only block-quantised tensors (f32 / f16 / bf16 pass through), and report a
    /// quantised tensor whose contiguous extent is not a whole number of 128-element blocks in
    /// `Report.skipped` instead of failing the run. With `--roles '*'` that is a fact about a few
    /// small roles, not an error the caller has to work around.
    pub only_quantised: bool,
}

/// Re-encode the matched roles as `q4_ag128` (dequantise the base's bytes, encode them again). The
/// other half of the same instrument: it puts a *known* amount of quantisation noise into named roles
/// of a model that works, which is how you tell "this checkpoint's weights are different" apart from
/// "this model cannot tolerate any re-quantisation". It is also how you build a uniform-`q4_ag128`
/// image out of a GGUF that is already known good (`Docs/bench.md` §12). `Report.replaced` carries the
/// encoder's own mean and worst block error per tensor, so the comparison is quantitative.
pub fn requant(base: &Path, opts: &Options, out: &Path, alignment: u64) -> Result<Report> {
    use crate::dq::{q4ag_encode, Mat, Q4AG_BLOCK, Q4AG_BYTES};
    use crate::qtypes::ty;
    let a = Gguf::open(base)?;
    let plain = |t: u32| matches!(t, ty::F32 | ty::F16 | ty::BF16);
    let mut rep = Report::default();
    let mut w = Writer::create(out, alignment)?;
    for (k, v) in a.kv() {
        w.kv(k, v.clone());
    }
    let mut plan: Vec<(usize, bool, &crate::gguf::TensorInfo)> = Vec::new();
    for t in a.tensors() {
        let want = patterns_match(opts.patterns, &t.name) && !patterns_match(opts.keep, &t.name);
        let hit = want && !(opts.only_quantised && plain(t.ty));
        let blocks_ok = t.ne[0] % Q4AG_BLOCK as u64 == 0;
        if want && !blocks_ok {
            require!(
                opts.only_quantised,
                Error::msg(format!(
                    "requant: {} has a contiguous extent of {}, which is not a whole number of \
                     128-element blocks",
                    t.name, t.ne[0]
                ))
            );
            rep.skipped.push(format!("{}: extent {} is not a whole number of blocks", t.name, t.ne[0]));
        }
        let do_it = hit && blocks_ok;
        let idx = w.reserve(&t.name, &t.ne, t.n_dims, if do_it { ty::Q4_AG128 } else { t.ty })?;
        plan.push((idx, do_it, t));
    }
    w.finish_header()?;
    for (idx, hit, t) in plan {
        if !hit {
            rep.kept += 1;
            w.write_at(idx, a.tensor_data(t))?;
            continue;
        }
        let m = Mat::by_name(&a, &t.name)?;
        let (mut row, mut blk) = (vec![0.0f32; m.ne0], vec![0u8; Q4AG_BYTES]);
        let mut bytes = Vec::with_capacity(m.ne0 / Q4AG_BLOCK * Q4AG_BYTES * m.ne1);
        let (mut worst, mut sum, mut n_blk) = (0.0f32, 0.0f64, 0usize);
        for j in 0..m.ne1 {
            m.dequant_row(j, &mut row);
            for b in 0..m.ne0 / Q4AG_BLOCK {
                let e = q4ag_encode(&row[b * Q4AG_BLOCK..][..Q4AG_BLOCK], &mut blk);
                worst = worst.max(e);
                sum += f64::from(e);
                n_blk += 1;
                bytes.extend_from_slice(&blk);
            }
        }
        w.write_at(idx, &bytes)?;
        rep.replaced.push(format!(
            "{:<34} {} -> q4_ag128   mean block error {:.3e}  worst {:.3e}",
            t.name,
            crate::qtypes::name(t.ty),
            sum / n_blk as f64,
            worst
        ));
    }
    w.finish()?;
    rep.out_bytes = std::fs::metadata(out)?.len();
    Ok(rep)
}

fn patterns_match(patterns: &[String], name: &str) -> bool {
    patterns.iter().any(|p| matches(p, name))
}

#[derive(Debug, Default)]
pub struct Report {
    /// Tensors taken from the other file, in base order.
    pub replaced: Vec<String>,
    /// Tensors the base has and the result keeps.
    pub kept: usize,
    /// Patterns that matched nothing — almost always a typo, and it would otherwise report a clean
    /// run that changed nothing.
    pub unmatched: Vec<String>,
    /// What a sweep left on its existing encoding (not block-quantised, or an extent that is not a
    /// whole number of blocks). Reported so a sweep's coverage is visible, not silent.
    pub skipped: Vec<String>,
    pub out_bytes: u64,
}

/// Write `out` = `base` with every tensor whose name matches one of `patterns` replaced by the
/// same-named tensor of `other`.
pub fn splice(base: &Path, other: &Path, patterns: &[String], out: &Path, alignment: u64) -> Result<Report> {
    let (a, b) = (Gguf::open(base)?, Gguf::open(other)?);
    require!(
        a.arch()? == b.arch()?,
        Error::msg(format!(
            "splice: {} is a {} model, {} is a {} model",
            base.display(),
            a.arch()?,
            other.display(),
            b.arch()?
        ))
    );
    let mut rep = Report::default();
    let mut plan: Vec<(usize, bool, &crate::gguf::TensorInfo)> = Vec::new();
    let mut w = Writer::create(out, alignment)?;
    for (k, v) in a.kv() {
        w.kv(k, v.clone());
    }
    for t in a.tensors() {
        let hit = patterns.iter().any(|p| matches(p, &t.name));
        let from_other = hit && b.has_tensor(&t.name);
        let info = if from_other {
            let o = b.tensor(&t.name)?;
            require!(
                o.n_elts() == t.n_elts(),
                Error::msg(format!(
                    "splice: {} has {} elements in the base and {} in {}",
                    t.name,
                    t.n_elts(),
                    o.n_elts(),
                    other.display()
                ))
            );
            rep.replaced.push(t.name.clone());
            o
        } else {
            if hit {
                // A pattern that selected a name the other file does not have is not a replacement;
                // say so rather than quietly keeping the base's tensor.
                rep.unmatched.push(format!("{} (no such tensor in {})", t.name, other.display()));
            }
            rep.kept += 1;
            t
        };
        let idx = w.reserve(&info.name, &info.ne, info.n_dims, info.ty)?;
        plan.push((idx, from_other, info));
    }
    w.finish_header()?;
    for (idx, src, info) in plan {
        w.write_at(idx, if src { &b } else { &a }.tensor_data(info))?;
    }
    for p in patterns {
        if !rep.replaced.iter().any(|n| matches(p, n)) && !rep.unmatched.iter().any(|n| matches(p, n)) {
            rep.unmatched.push(p.clone());
        }
    }
    w.finish()?;
    rep.out_bytes = std::fs::metadata(out)?.len();
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Value;

    #[test]
    fn glob_patterns_match_the_role_names_they_are_typed_with() {
        assert!(matches("blk.*.attn_q.weight", "blk.11.attn_q.weight"));
        assert!(matches("blk.*.ssm_*", "blk.0.ssm_out.weight"));
        assert!(!matches("*.attn_norm.weight", "output_norm.weight"));
        assert!(matches("output_norm.weight", "output_norm.weight"));
        assert!(!matches("blk.*.attn_q.weight", "blk.11.attn_qkv_gate.weight"));
        assert!(matches("*", "token_embd.weight"));
        assert!(!matches("blk.?.x", "blk.11.x"));
    }

    /// A two-tensor file each, one shared name. The result must carry the metadata and the untouched
    /// tensor from the base, and the named tensor's bytes *and element type* from the other file.
    fn tiny(path: &Path, swap_ty: u32, swap_ne: u64, bytes: &[u8], marker: &str) {
        let mut w = Writer::create(path, 32).unwrap();
        w.kv("general.architecture", Value::Str("novaloop".into()));
        w.kv("general.name", Value::Str(marker.into()));
        let t1 = w.reserve("keep.weight", &[8, 1, 1, 1], 1, 0).unwrap(); // f32
        let t2 = w.reserve("swap.weight", &[swap_ne, 1, 1, 1], 1, swap_ty).unwrap();
        let keep = by_name(8);
        w.finish_header().unwrap();
        w.write_at(t1, &keep).unwrap();
        w.write_at(t2, bytes).unwrap();
        w.finish().unwrap();
    }
    fn by_name(n: u64) -> Vec<u8> {
        (0..n as usize).flat_map(|i| (i as f32).to_le_bytes()).collect()
    }
    fn f32_bytes(n: u64) -> Vec<u8> {
        by_name(n)
    }

    #[test]
    fn a_spliced_image_takes_bytes_and_type_from_the_other_file_only() {
        let dir = std::env::temp_dir().join(format!("sn-splice-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b, o) = (dir.join("a.gguf"), dir.join("b.gguf"), dir.join("o.gguf"));
        // The other file's `swap.weight` is q6_k: one super-block, 256 weights in 210 bytes.
        let q6k = vec![0xABu8; 210];
        tiny(&a, 0, 256, &f32_bytes(256), "base");
        tiny(&b, crate::qtypes::ty::Q6_K, 256, &q6k, "other");

        let rep = splice(&a, &b, &["blk.*.nope".into(), "swap.weight".into()], &o, 32).unwrap();
        assert_eq!(rep.replaced, vec!["swap.weight".to_string()]);
        assert_eq!(rep.kept, 1);
        // A pattern that selected nothing is reported, not silently ignored.
        assert_eq!(rep.unmatched, vec!["blk.*.nope".to_string()]);

        let g = Gguf::open(&o).unwrap();
        assert_eq!(g.str("general.name").unwrap(), "base", "metadata comes from the base");
        assert_eq!(g.tensors().len(), 2);
        let sw = g.tensor("swap.weight").unwrap();
        assert_eq!(sw.ty, crate::qtypes::ty::Q6_K, "the element type travels with the bytes");
        assert_eq!(g.tensor_data(sw), &q6k[..]);
        let keep = g.tensor("keep.weight").unwrap();
        assert_eq!(g.tensor_data(keep), &by_name(8)[..]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_two_files_have_to_be_talking_about_the_same_tensor() {
        let dir = std::env::temp_dir().join(format!("sn-splice2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b, o) = (dir.join("a.gguf"), dir.join("b.gguf"), dir.join("o.gguf"));
        tiny(&a, 0, 256, &f32_bytes(256), "base");
        tiny(&b, 0, 128, &f32_bytes(128), "other");
        let e = splice(&a, &b, &["swap.weight".into()], &o, 32).unwrap_err().to_string();
        assert!(e.contains("256 elements in the base and 128"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
