#!/usr/bin/env python3
"""Tools/score-gate.py — run the quality gates of `Docs/custom-quant-plan.md` §4 over one image.

`sn score` is the instrument; this is the *gate*: it scores one model over the frozen corpus
(`Docs/golden-awq/score/*.ids` + every prompt in `Docs/golden/expected.tsv`, 1378 positions), writes
the rows as JSON, and compares them against a reference run. `sn score --against` prints the same
numbers for one pair; this wraps it because G3, G4 and G5 each ask the question of many images, and
because the pass rules belong next to the numbers:

  G3  coherence + perplexity   mean CE < 4.0 nats (hard) and ppl <= the plan's margin
  G5  greedy stability (D1)    of the positions whose argmax moved, >= 98 % keep the reference's
                               top-1 inside our top-k (k = --top, default 16)

The containment rule is D1's ruling, not top-1 agreement: `Docs/bench.md` §12 showed top-1 >= 99 % is
unreachable by any re-quantisation at 4.19 bpw in a model whose decode plan visits 33 physical blocks
57 times per token. Agreement is still printed - it is the number the plan retired, and a gate nobody
can see is a gate nobody trusts.

Nothing here runs a model: the engine work is `sn score`, and this file only reads its JSON.

usage: score-gate.py --model <image.gguf> [--ref <ref.json>] [--out <out.json>]
                     [--label NAME] [--top K] [--ctx N] [--reps N] [--sn PATH] [--quiet]

  --ref F   a reference `sn score --out` JSON (G3's baseline is the Q4_K_M release's own rows).
            Without it only the absolute numbers (CE / ppl) are gated.
  --out F   where to write this run's rows; REQUIRED with --ref if the run is to be cited later,
            since a G4 table without its rows is not reproducible.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORE_IDS = os.path.join(ROOT, "Docs", "golden-awq", "score")
EXPECTED = os.path.join(ROOT, "Docs", "golden", "expected.tsv")

# The pass rules, verbatim from Docs/custom-quant-plan.md §4 (D1 ratified 2026-12-02).
CE_HARD = 4.0
PPL_G3 = 10.44          # the double-quant image measured 10.640; the plan's kill switch is -0.2 ppl
CONTAIN_G5 = 98.0       # % of moved argmaxes that still rank the reference's top-1 inside top-k
DEGRADE_G4 = 0.04       # nats/token a single role family may cost


def corpus():
    """[(id, ids)] over the frozen corpus: the score ids files, then the golden prompts."""
    out = []
    for fn in sorted(os.listdir(SCORE_IDS)):
        if fn.endswith(".ids"):
            p = os.path.join(SCORE_IDS, fn)
            out.append((os.path.splitext(fn)[0], [int(x) for x in open(p).read().split()]))
    for line in open(EXPECTED):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("\t")
        ids = [int(x) for x in f[1].split(",") if x.strip().isdigit()]
        if len(ids) > 1:
            out.append((f[0], ids))
    return out


def run_score(sn, model, prompts, out_json, top, ctx):
    """One `sn score` pass, rows written to out_json; returns the parsed rows."""
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for pid, ids in prompts:
            p = os.path.join(td, pid + ".ids")
            open(p, "w").write(" ".join(str(i) for i in ids))
            paths.append(p)
        cmd = [sn, "score", "--model", model, "--top", str(top), "--ctx", str(ctx),
               "--out", out_json] + paths
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout + "\n" + r.stderr + "\n")
            raise SystemExit(f"{model}: sn score failed")
    return json.load(open(out_json))


def rows_by_prompt(scored):
    return {p["id"]: p["rows"] for p in scored["prompts"]}


def compare(ref, cand):
    """The §4 numbers, computed from two row sets (ref = the baseline)."""
    agg = dict(positions=0, agree=0, dis=0, ranked=0, lp_ref=0.0, lp_cand=0.0, topk=0, topk_seen=0)
    per = {}
    for pid, ra in rows_by_prompt(ref).items():
        rb = rows_by_prompt(cand).get(pid)
        if rb is None:
            raise SystemExit(f"{cand['model']}: prompt {pid} was not scored")
        b = {r["pos"]: r for r in rb}
        p = dict(positions=0, agree=0, dis=0, ranked=0, ce_ref=0.0, ce_cand=0.0)
        for a in ra:
            x = b.get(a["pos"])
            if x is None:
                continue
            p["positions"] += 1
            agg["positions"] += 1
            p["ce_ref"] += -a["lp"]
            p["ce_cand"] += -x["lp"]
            agg["lp_ref"] += -a["lp"]
            agg["lp_cand"] += -x["lp"]
            ta = a["top"][0][0] if a["top"] else None
            tb = x["top"][0][0] if x["top"] else None
            if ta is not None and ta == tb:
                p["agree"] += 1
                agg["agree"] += 1
            else:
                p["dis"] += 1
                agg["dis"] += 1
                if any(t[0] == ta for t in x["top"]):
                    p["ranked"] += 1
                    agg["ranked"] += 1
            ids = {t[0] for t in x["top"]}
            agg["topk_seen"] += len(a["top"])
            agg["topk"] += sum(1 for t in a["top"] if t[0] in ids)
        per[pid] = p
    return agg, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", default="", help="reference sn.score JSON (the G3/G4/G5 baseline)")
    ap.add_argument("--out", default="", help="write this run's rows here")
    ap.add_argument("--label", default="")
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--sn", default=os.path.join(ROOT, "Engine/target/release/sn"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    prompts = corpus()
    npos = sum(len(i) - 1 for _, i in prompts)
    out_json = args.out or tempfile.mkstemp(suffix=".json", prefix="score-gate-")[1]
    scored = run_score(args.sn, args.model, prompts, out_json, args.top, args.ctx)
    label = args.label or os.path.basename(args.model)
    ce, ppl = scored["mean_ce"], scored["ppl"]

    print(f"{'# ' + label if args.label else label}: {scored['positions']} positions")
    print(f"  G3 mean CE    {ce:>8.4f} nats   ppl {ppl:>10.3f}   (gate CE < {CE_HARD}"
          + (f", ppl <= {PPL_G3} vs the double-quant 10.640" if args.ref else "") + ")")
    fails = []
    if ce >= CE_HARD:
        fails.append(f"G3 CE {ce:.4f} >= {CE_HARD}")
    if args.ref and ppl > PPL_G3:
        fails.append(f"G3 ppl {ppl:.3f} > {PPL_G3}")

    if args.ref:
        ref = json.load(open(args.ref))
        agg, per = compare(ref, scored)
        dce = (agg["lp_cand"] - agg["lp_ref"]) / agg["positions"]
        cont = 100.0 * agg["ranked"] / max(agg["dis"], 1)
        print(f"  vs {ref['model']}")
        print(f"     CE            {agg['lp_ref'] / agg['positions']:>8.4f} -> "
              f"{agg['lp_cand'] / agg['positions']:>8.4f}   (dCE {dce:+.4f} nats/token)")
        print(f"     top-1         {agg['agree']:>5}/{agg['positions']} = "
              f"{100.0 * agg['agree'] / agg['positions']:>5.1f} %   "
              f"(retired as an equivalence test by D1)")
        print(f"     G5 moved argmaxes {agg['dis']:>4}, of which {agg['ranked']:>4} keep the "
              f"reference's top-1 inside top-{args.top} = {cont:.1f} %  (gate >= {CONTAIN_G5} %)")
        print(f"     top-{args.top} overlap {100.0 * agg['topk'] / max(agg['topk_seen'], 1):.1f} %")
        if args.top >= 16 and cont < CONTAIN_G5:
            fails.append(f"G5 containment {cont:.1f} % < {CONTAIN_G5} %")
        if not args.quiet:
            print(f"     {'prompt':<20} {'pos':>5} {'agree':>6} {'dCE':>8}")
            for pid, p in sorted(per.items()):
                print(f"     {pid:<20} {p['positions']:>5} "
                      f"{100.0 * p['agree'] / max(p['positions'], 1):>5.1f}% "
                      f"{(p['ce_cand'] - p['ce_ref']) / max(p['positions'], 1):>+8.4f}")

    print("  " + ("GATE FAIL: " + "; ".join(fails) if fails else
                  "gates run here: " + ("G3" if args.ref else "G3(absolute)")
                  + (" G5" if args.ref and args.top >= 16 else "") + " - no failure"))
    if not args.out:
        print(f"  rows written to {out_json}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
