#!/usr/bin/env bash
# Tools/phase2-gates.sh — the gate ladder of `Docs/custom-quant-plan.md` §4, run in order.
#
# One image, every gate that a weight-encoding change can be judged by, cheapest first, each writing
# its own log so a failure names itself:
#
#   G1  lattice fidelity vs the bf16 source      Tools/orig-audit.py --mode weights   (no GPU, no corpus)
#   G2  GPU == CPU oracle                        sn run --ref-tokens
#   G3/G5  CE / perplexity / top-16 containment Tools/score-gate.py  (needs the reference rows)
#   G7  paired throughput + the device path      Tools/quant-ab.py, sn gpu gemm/prefill/phase6
#   G8  long context + MTP acceptance            sn run --ctx 8192 / --draft 1
#
# G0 (the encoder's self-report) is printed by `sn convert quant` itself and is not repeated here.
# G4 (per-family splice ablation) is its own run — it builds images, so it is driven by
# Tools/phase2-ablate.sh. G6 (behaviour) is the serving suite: Tools/{text,chat,openai}-check.py.
#
# Null controls first, every time: the reference is always scored into its own rows file first
# (`--ref-rows`), and G1's `--self-control` re-runs the lattice test with the candidate as its own
# truth, where the only acceptable answer is corr 1.0 and 100 % within half a step.
#
# usage: phase2-gates.sh --image <image.gguf> [--label NAME]
#                        [--ref-gguf <Q4_K_M.gguf>] [--ref-rows <ref.json>]
#                        [--gates g1,g2,g3,g7,g8] [--outdir DIR] [--rounds N]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SN="$ROOT/Engine/target/release/sn"
REF_GGUF=/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf
ORIG=/home/justin/Documents/AI/Models/SenseLoop/orig
IMG="" LABEL="" REF_ROWS="" GATES=g1,g2,g3,g7,g8 OUTDIR=/tmp/gates ROUNDS=5 LAYERS=0,3,16,27
while [ $# -gt 0 ]; do
  case "$1" in
    --image) IMG=$2; shift 2;; --label) LABEL=$2; shift 2;;
    --ref-gguf) REF_GGUF=$2; shift 2;; --ref-rows) REF_ROWS=$2; shift 2;;
    --gates) GATES=$2; shift 2;; --outdir) OUTDIR=$2; shift 2;;
    --rounds) ROUNDS=$2; shift 2;; --layers) LAYERS=$2; shift 2;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -n "$IMG" ] || { echo "phase2-gates.sh --image <image.gguf> [...]" >&2; exit 2; }
mkdir -p "$OUTDIR"
LABEL=${LABEL:-$(basename "$IMG")}
has() { case ",$GATES," in *",$1,"*) return 0;; *) return 1;; esac; }
SUM="$OUTDIR/$LABEL.summary"
: > "$SUM"
note() { echo "$@" | tee -a "$SUM"; }
note "== $LABEL: $IMG"

if has g1; then
  # The instrument's own null control first: the same reader against the same bytes must be exact.
  python3 "$ROOT/Tools/orig-audit.py" --mode weights --gguf "$IMG" --ref-gguf "$IMG" --sides gguf \
      --roles gate --layers 0 > "$OUTDIR/$LABEL.g1-self.log" 2>&1
  note "G1 self-control   : $(grep -E '^ *0 ' "$OUTDIR/$LABEL.g1-self.log" | head -1)"
  python3 "$ROOT/Tools/orig-audit.py" --mode weights --gguf "$IMG" --sides gguf --roles '*' \
      --layers "$LAYERS" > "$OUTDIR/$LABEL.g1.log" 2>&1
  note "G1 worst role     :"
  python3 - "$OUTDIR/$LABEL.g1.log" >> "$SUM" <<'PY'
import re, sys
worst = {}
for ln in open(sys.argv[1]):
    f = ln.split()
    m = re.search(r'\|\s*([\d.]+)%', ln)
    if m and f and f[0].isdigit():
        role = f[1]
        half = float(f[-4].rstrip('%'))
        worst.setdefault(role, [999.0, 0.0])
        worst[role][0] = min(worst[role][0], half)
        worst[role][1] = max(worst[role][1], float(m.group(1)))
for r, (h, rel) in sorted(worst.items(), key=lambda kv: kv[1][0]):
    print(f"  {r:<14} within half a step {h:>6.1f} %   relative RMS error vs source {rel:>6.2f} %")
print(f"  GATE (>= 99 % within half a step): "
      f"{'PASS' if all(v[0] >= 99.0 for v in worst.values()) and worst else 'FAIL'}")
PY
  tail -1 "$SUM"
fi

if has g2; then
  timeout 900 "$SN" run --model "$IMG" --golden p1-capital --ref-tokens 8 \
      > "$OUTDIR/$LABEL.g2.log" 2>&1
  note "G2 GPU vs CPU     : $(grep -E 'worst logits NMSE|GATE \(logits\)' "$OUTDIR/$LABEL.g2.log" | tr '\n' ' ')"
fi

if has g3; then
  args=(--model "$IMG" --label "$LABEL" --out "$OUTDIR/$LABEL.score.json")
  [ -n "$REF_ROWS" ] && args+=(--ref "$REF_ROWS")
  python3 "$ROOT/Tools/score-gate.py" "${args[@]}" > "$OUTDIR/$LABEL.g3.log" 2>&1
  grep -E "G3 mean CE|CE  |G5 |GATE" "$OUTDIR/$LABEL.g3.log" | tee -a "$SUM"
fi

if has g7; then
  timeout 900 "$SN" gpu gemm --model "$IMG" > "$OUTDIR/$LABEL.g7-gemm.log" 2>&1
  # Not `grep -c fail`: the line that says "58 checks, 0 failing" contains the word, and the plan's own
  # trap is reading that as a failure (or, worse, reading its absence as a pass).
  note "G7 device gemm    : $(grep -E '[0-9]+ checks, [0-9]+ failing' "$OUTDIR/$LABEL.g7-gemm.log" | tail -1)"
  note "G7 types exercised: $(grep -oE 'q4_ag128|q4_k|q6_k' "$OUTDIR/$LABEL.g7-gemm.log" | sort -u | tr '\n' ' ')"
  timeout 1200 "$SN" gpu phase6 --model "$IMG" > "$OUTDIR/$LABEL.g7-phase6.log" 2>&1
  note "G7 phase6         : $(grep -E '[0-9]+ checks, [0-9]+ failing|GATE' "$OUTDIR/$LABEL.g7-phase6.log" | tail -1)"
  if [ -f "$REF_GGUF" ]; then
    python3 "$ROOT/Tools/quant-ab.py" "$REF_GGUF" "$IMG" --rounds "$ROUNDS" \
        > "$OUTDIR/$LABEL.g7-ab.log" 2>&1
    grep -E "paired|delta|median|per round|bytes|PASS|FAIL|t/s" "$OUTDIR/$LABEL.g7-ab.log" | tail -14 | tee -a "$SUM"
  fi
fi

if has g8; then
  timeout 1200 "$SN" run --model "$IMG" --golden p5-loop-pressure --ctx 8192 \
      > "$OUTDIR/$LABEL.g8.log" 2>&1
  note "G8 long context   : $(grep -E 'top-1|GATE|NMSE' "$OUTDIR/$LABEL.g8.log" | tail -2 | tr '\n' ' ')"
  timeout 1200 "$SN" run --model "$IMG" --golden p1-capital --draft 1 --sp-check \
      > "$OUTDIR/$LABEL.g8-mtp.log" 2>&1
  note "G8 MTP            : $(grep -iE 'accept|sp-check|GATE' "$OUTDIR/$LABEL.g8-mtp.log" | tail -3 | tr '\n' ' ')"
fi
note "logs in $OUTDIR/$LABEL.*"
