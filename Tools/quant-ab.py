#!/usr/bin/env python3
"""Tools/quant-ab.py — what is a weight-encoding change actually worth on this card?

A weight roofline says "these two checkpoints stream N and M bytes per decoded token". It does not
say what that costs, and the difference between the two is where a quantisation plan lives or dies.
This tool runs the same decode program against both files **in interleaved pairs** (A,B / A,B / … so
clock drift hits both sides), and puts the measured step delta next to the byte-model prediction
computed from Tools/roofline.py for the two files. The number it prints that no doc has a right to
assume is the **marginal bandwidth**: delta-bytes / delta-time — the rate at which the bytes that
differ between the two files were actually being paid for. If that is not the card's achievable
bandwidth, the byte model does not carry the prediction, and any plan justified by it
(Docs/awq-plan.md §2, §12A) has to be re-scored before it is built.

usage: quant-ab.py <modelA.gguf> <modelB.gguf>
                   [--ids F] [--ctx N] [--reps N] [--rounds N] [--sn PATH] [--draft K]
                   [--bw GBPS] [--class SPEC ...]

  --ids F             token-id prompt (default the Phase 9 prompt of record, Docs/bench.md §8.6)
  --reps N            graph replays per measurement (default 100)
  --rounds N          paired measurements (default 3)
  --class SPEC ...    also attribute the step: run the pair again with every op dropped whose label
                      contains the substring, and charge the class by the difference of "with" and
                      "without" (a program with ops dropped computes wrong values by construction,
                      Docs/bench.md §8.3 - it is a timing instrument, and the only way to charge a
                      class of weights). SPEC is a tensor-name substring, used for the byte delta read
                      out of the two plans; write `name=label` when the op label is not the tensor name
                      (`output.weight=output head`). Each class then gets a predicted-vs-measured row.
                      Include a class whose bytes barely differ (e.g. `attn_v`) as a noise control.

The measured quantity is the `--bench N` line of `sn run`: replays of the captured decode program,
nothing else in the loop.
"""
import json
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = re.compile(r"([\d.]+) ms/token = ([\d.]+) t/s")


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if p.returncode != 0:
        sys.exit(f"command failed ({' '.join(cmd)}):\n{p.stdout}\n{p.stderr}")
    return p.stdout


def plan(path):
    """bytes/token plus the per-tensor table, from the tool that owns that arithmetic."""
    return json.loads(run(["python3", "Tools/roofline.py", path, "--json"]))


def bench(sn, model, ids, ctx, reps, draft, drop=None):
    cmd = [sn, "run", "--model", model, "--ids", ids, "-n", "64", "--ctx", str(ctx),
           "--draft", str(draft), "--bench", str(reps)]
    if drop:
        cmd += ["--drop-match", drop]
    out = run(cmd)
    m = BENCH.search(out)
    if not m:
        sys.exit(f"no bench line for {model} drop={drop}:\n{out[-2000:]}")
    return float(m.group(1)), float(m.group(2))


def paired(sn, a, b, ids, ctx, reps, rounds, draft, drop=None):
    """Interleaved A,B measurements. Returns (ms_a[], ms_b[], delta[]) with delta = b - a."""
    ma, mb = [], []
    for r in range(1, rounds + 1):
        x = bench(sn, a, ids, ctx, reps, draft, drop)[0]
        y = bench(sn, b, ids, ctx, reps, draft, drop)[0]
        ma.append(x)
        mb.append(y)
        print(f"  round {r:<3} A {x:8.3f} ms   B {y:8.3f} ms   B-A {y - x:+7.3f} ms")
    return ma, mb, [y - x for x, y in zip(ma, mb)]


def class_cost(sn, model, ids, ctx, reps, rounds, draft, cls):
    """One model, one class: per-round (full step - step without the class). Pairing the two runs
    inside one round is what makes the estimate survive clock drift."""
    out = []
    for r in range(1, rounds + 1):
        full = bench(sn, model, ids, ctx, reps, draft)[0]
        kept = bench(sn, model, ids, ctx, reps, draft, drop=cls)[0]
        out.append(full - kept)
        print(f"  round {r:<3} full {full:8.3f} ms   without '{cls}' {kept:8.3f} ms"
              f"   class {full - kept:+7.3f} ms")
    return out


def class_bytes(pa, pb, substr):
    """GB/token that the tensors whose name contains `substr` differ by, per the two plans."""
    da = {t["name"]: t["bytes_per_token"] for t in pa["tensors"]}
    db = {t["name"]: t["bytes_per_token"] for t in pb["tensors"]}
    names = {n for n in set(da) | set(db) if substr in n}
    return (sum(db.get(n, 0) for n in names) - sum(da.get(n, 0) for n in names)) / 1e9, len(names)


def main():
    argv = sys.argv[1:]
    if len(argv) < 2 or argv[0].startswith("-"):
        sys.exit(__doc__)
    a, b = argv[0], argv[1]
    sn = arg(argv, "--sn", "Engine/target/release/sn")
    ids = arg(argv, "--ids", "Docs/golden/tokens/phase9-prompt.ids")
    ctx = int(arg(argv, "--ctx", "2048"))
    reps = int(arg(argv, "--reps", "100"))
    rounds = int(arg(argv, "--rounds", "3"))
    draft = int(arg(argv, "--draft", "0"))
    bw = float(arg(argv, "--bw", "215"))
    classes = [argv[i + 1] for i, v in enumerate(argv) if v == "--class"]
    crounds = int(arg(argv, "--crounds", str(max(1, rounds // 2))))

    pa, pb = plan(a), plan(b)
    ba, bb = pa["bytes_per_token"] / 1e9, pb["bytes_per_token"] / 1e9
    print(f"A: {a}\nB: {b}")
    print(f"prompt {ids}  ctx={ctx}  draft={draft}  reps={reps}  rounds={rounds}  "
          f"paired A/B, {bw:.0f} GB/s model of record")
    print(f"bytes/token    A {ba:8.3f} GB   B {bb:8.3f} GB   ({100 * (bb - ba) / ba:+.2f} %)")

    def report(tag, ma, mb, db_gb):
        med_a, med_b = statistics.median(ma), statistics.median(mb)
        dm = statistics.median([y - x for x, y in zip(ma, mb)])
        spread = max(max(ma) - min(ma), max(mb) - min(mb))
        pred = db_gb * 1e3 / bw
        print(f"\n{tag}: bytes/token differ by {db_gb:+.4f} GB")
        print(f"  median step   A {med_a:8.3f} ms   B {med_b:8.3f} ms   "
              f"({100 * (med_a / med_b - 1):+.2f} % t/s)")
        print(f"  paired delta  median {dm:+7.3f} ms   (per-round spread "
              f"{spread:.3f} ms; deltas {[f'{d:+.2f}' for d in [y - x for x, y in zip(ma, mb)]]})")
        print(f"  byte model at {bw:.0f} GB/s predicts {pred:+7.3f} ms")
        if abs(dm) > 1e-6 and abs(db_gb) > 1e-9:
            print(f"  marginal bandwidth of those bytes: {abs(db_gb) / abs(dm) * 1e3:7.1f} GB/s")
            print(f"  measured / predicted = {dm / pred:5.2f}   "
                  f"(Docs/awq-plan.md §12A gate: 1.00 +/- 0.10)")
        return dm

    ma, mb, _ = paired(sn, a, b, ids, ctx, reps, rounds, draft)
    report("whole program", ma, mb, bb - ba)

    for spec in classes:
        name, _, label = spec.partition("=")
        label = label or name
        db_gb, n = class_bytes(pa, pb, name)
        if n == 0:
            print(f"\n--class {name}: no tensor of either file matches")
            continue
        print(f"\n--- class '{name}' (drop-match '{label}'; {n} tensors, "
              f"{db_gb:+.4f} GB/token between the two files) ---")
        # Per model: what does the class cost there? Then the difference of those is the class's
        # contribution to the whole-program delta, measured rather than modelled.
        cost = {}
        for tag, m in (("A", a), ("B", b)):
            cs = class_cost(sn, m, ids, ctx, reps, crounds, draft, label)
            cost[tag] = statistics.median(cs)
            print(f"  {tag}: class cost median {cost[tag]:7.3f} ms")
        dm = cost["B"] - cost["A"]
        pred = db_gb * 1e3 / bw
        print(f"  class cost changed by {dm:+.3f} ms; byte model predicts {pred:+.3f} ms", end="")
        if abs(dm) > 1e-3:
            print(f"; marginal bandwidth {abs(db_gb) / abs(dm) * 1e3:.1f} GB/s")
        else:
            print(" (no measurable change)")


if __name__ == "__main__":
    main()
