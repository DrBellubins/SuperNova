//! `sn convert` — the AWQ/safetensors bridge (`Docs/awq-plan.md` §5 option S1, §12 phase B).
//!
//! One command, one artefact: an HF checkpoint directory in, an engine-native GGUF-shaped image out.
//! Everything the rest of the engine does with a model — `sn dump --plan`, the CPU oracle, the GPU
//! substrate, the serving suite — then runs on that image unchanged.

use std::path::PathBuf;

use sn_core::hf::{MtpQuant, Options};
use sn_core::require;
use sn_core::Result;

pub fn cmd_convert(
    positional: &[String],
    opt_val: &impl Fn(&str) -> Option<String>,
    flag: &impl Fn(&str) -> bool,
) -> Result<String> {
    let sub = positional.get(1).map(|s| s.as_str()).unwrap_or("");
    if sub == "splice" {
        return cmd_splice(opt_val, flag);
    }
    if sub == "requant" {
        return cmd_requant(opt_val, flag);
    }
    if sub != "hf" {
        return Ok("sn convert hf --in <checkpoint-dir> --out <image.gguf> \
                   [--mtp quantize|f32] [--jobs N] [--dry-run]\n\
                   sn convert splice --base <image.gguf> --other <other.gguf> \
--roles '<glob>,<glob>' --out <out.gguf>\n".into());
    }
    let dir = opt_val("--in")
        .or_else(|| positional.get(2).cloned())
        .ok_or_else(|| sn_core::Error::msg("convert hf needs --in <checkpoint-dir>"))?;
    let out = opt_val("--out")
        .ok_or_else(|| sn_core::Error::msg("convert hf needs --out <image.gguf>"))?;
    let mtp = match opt_val("--mtp").as_deref() {
        None | Some("quantize") | Some("q4ag") => MtpQuant::Quantize,
        Some("f32") => MtpQuant::F32,
        Some(other) => {
            return Err(sn_core::Error::msg(format!(
                "--mtp expects quantize or f32, got {other}"
            )))
        }
    };
    let jobs = match opt_val("--jobs") {
        Some(v) => v.parse::<usize>().map_err(|_| sn_core::Error::msg("--jobs wants a count"))?,
        None => 0,
    };
    let opts = Options { mtp, jobs, alignment: 32, dry_run: flag("--dry-run") };
    let dir = PathBuf::from(&dir);
    let t0 = std::time::Instant::now();
    let (rep, hp) = sn_core::hf::convert(&dir, &PathBuf::from(&out), &opts)?;

    let mut s = String::new();
    s.push_str(&format!(
        "convert hf: {} ({} tensors, {:.3} GB of data) -> {}\n",
        dir.display(),
        rep.source_tensors,
        rep.source_bytes as f64 / 1e9,
        out
    ));
    s.push_str(&format!(
        "  plan            : {} visits, {} physical blocks, {} vocab, {}",
        hp.n_layer_all,
        hp.n_layer_all - (hp.loop_count - 1) * (hp.loop_end - hp.loop_start),
        hp.vocab,
        hp.quant_label
    ));
    s.push('\n');
    s.push_str(&format!(
        "  image           : {} tensors, {:.3} GB stored, {} bytes of tensor data\n",
        rep.tensors,
        rep.stored_bytes as f64 / 1e9,
        rep.stored_bytes
    ));
    if rep.quant_worst_err > 0.0 {
        s.push_str(&format!(
            "  draft self-quant: largest absolute error {:.3e} (draft output only, never emitted tokens)\n",
            rep.quant_worst_err
        ));
    }
    let unused_bytes: u64 = rep.unused.iter().map(|(_, _, b)| *b).sum();
    s.push_str(&format!(
        "  not loaded      : {} tensors, {:.3} GB\n",
        rep.unused.len(),
        unused_bytes as f64 / 1e9
    ));
    // Report the classes, not 900 individual names.
    let mut by_reason: std::collections::BTreeMap<&str, (usize, u64)> = std::collections::BTreeMap::new();
    for (_, reason, b) in &rep.unused {
        let e = by_reason.entry(*reason).or_insert((0, 0));
        e.0 += 1;
        e.1 += *b;
    }
    for (reason, (n, b)) in &by_reason {
        s.push_str(&format!("      {reason:50} {n:>4} tensors {:>10.1} MB\n", *b as f64 / 1e6));
    }
    if opts.dry_run {
        s.push_str("  (dry run: no image written)\n");
        return Ok(s);
    }
    s.push_str(&format!(
        "  repack          : {:.1} s wall, {} worker(s), peak host {:.2} GB\n",
        rep.seconds,
        if opts.jobs == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
        } else {
            opts.jobs
        },
        rep.peak_rss as f64 / 1e9
    ));
    let mut rows: Vec<(String, u64, f64)> = rep.per_role.clone();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    s.push_str(&format!("  {:40}{:>12}{:>10}\n", "role", "bytes", "ms"));
    for (role, bytes, ms) in rows.iter().take(24) {
        s.push_str(&format!("  {role:40}{bytes:>12}{ms:>10.1}\n"));
    }
    if rows.len() > 24 {
        s.push_str(&format!("  ... {} more roles\n", rows.len() - 24));
    }
    let _ = t0;
    Ok(s)
}

/// `sn convert splice` — the AWQ phase F.0 instrument: an image that takes a named family of roles
/// out of another GGUF and every other byte from the base. `Docs/awq-plan.md` §12 Phase F.
fn cmd_splice(opt_val: &impl Fn(&str) -> Option<String>, _flag: &impl Fn(&str) -> bool) -> Result<String> {
    let need = |k: &str| -> Result<String> {
        opt_val(k).ok_or_else(|| sn_core::Error::msg(format!("convert splice needs {k}")))
    };
    let (base, other, out) = (need("--base")?, need("--other")?, need("--out")?);
    let patterns: Vec<String> = need("--roles")?
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    require!(!patterns.is_empty(), sn_core::Error::msg("--roles wants at least one name pattern"));
    let t0 = std::time::Instant::now();
    let rep = sn_core::splice::splice(
        std::path::Path::new(&base),
        std::path::Path::new(&other),
        &patterns,
        std::path::Path::new(&out),
        32,
    )?;
    let mut s = String::new();
    s.push_str(&format!(
        "splice: {} (+ {} tensors from {}) -> {} in {:.1} s\n",
        rep.kept,
        rep.replaced.len(),
        other,
        out,
        t0.elapsed().as_secs_f64()
    ));
    for n in rep.replaced.iter().take(12) {
        s.push_str(&format!("  swap  {n}\n"));
    }
    if rep.replaced.len() > 12 {
        s.push_str(&format!("  ... and {} more\n", rep.replaced.len() - 12));
    }
    for p in &rep.unmatched {
        s.push_str(&format!("  ! pattern matched nothing: {p}\n"));
    }
    s.push_str(&format!("  image {} bytes\n", rep.out_bytes));
    Ok(s)
}

/// `sn convert requant` — same instrument, other question: put a known amount of quantisation noise
/// into named roles, or sweep a whole trusted file onto one encoding. See `sn_core::splice::requant`.
fn cmd_requant(
    opt_val: &impl Fn(&str) -> Option<String>,
    flag: &impl Fn(&str) -> bool,
) -> Result<String> {
    let (base, out) = (
        opt_val("--base").ok_or_else(|| sn_core::Error::msg("convert requant needs --base"))?,
        opt_val("--out").ok_or_else(|| sn_core::Error::msg("convert requant needs --out"))?,
    );
    let list = |k: &str| -> Vec<String> {
        opt_val(k)
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    };
    let patterns = list("--roles");
    require!(!patterns.is_empty(), sn_core::Error::msg("--roles wants at least one name pattern"));
    let opts = sn_core::splice::Options {
        patterns: &patterns,
        keep: &list("--keep"),
        only_quantised: flag("--only-quantised"),
    };
    let rep = sn_core::splice::requant(std::path::Path::new(&base), &opts, std::path::Path::new(&out), 32)?;
    let mut s = format!(
        "requant: {} re-encoded, {} left as they were -> {} bytes\n",
        rep.replaced.len(),
        rep.kept,
        rep.out_bytes
    );
    for r in &rep.replaced {
        s.push_str(&format!("  {r}\n"));
    }
    for r in rep.skipped.iter().take(12) {
        s.push_str(&format!("  skipped {r}\n"));
    }
    if rep.skipped.len() > 12 {
        s.push_str(&format!("  ... and {} more skipped\n", rep.skipped.len() - 12));
    }
    for p in &rep.unmatched {
        s.push_str(&format!("  ! pattern matched nothing: {p}\n"));
    }
    Ok(s)
}
