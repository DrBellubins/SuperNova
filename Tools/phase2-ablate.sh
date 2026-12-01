#!/usr/bin/env bash
# Tools/phase2-ablate.sh — gate **G4**: which role family is actually paying the quality bill?
#
# `Docs/custom-quant-plan.md` §4 G4: splice the two images into each other **in both directions**, one
# role family at a time, and score every hybrid against the reference's own rows:
#
#   A<-f   base = the reference (q4_k everywhere), family f taken from the candidate (q4_ag128)
#          -> "how much does moving this family to the fast encoding cost?" - the mixed-build question
#   B<-f   base = the candidate (q4_ag128 everywhere), family f taken back from the reference
#          -> "how much of the candidate's damage belongs to this family?"
#
# The asymmetry between the two columns is the part worth reading: a family whose damage is the same
# in both directions is a property of the encoding, while one that only hurts going one way is a
# property of what the rest of that model sees. Two null controls run first, and they are not
# decoration: base + a pattern that matches nothing must reproduce the base's rows exactly (ΔCE
# +0.0000, `Docs/awq-plan.md` §12F), and without that a "no change" row is uninterpretable.
#
# usage: phase2-ablate.sh --a <reference.gguf> --b <candidate.gguf> --ref-rows <ref.score.json>
#                         [--families ffn,attn,gdn,proj_out,gdn_out,embed,head]
#                         [--sn PATH] [--outdir DIR] [--keep]
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SN="$ROOT/Engine/target/release/sn"
A=""; B=""; REF=""; FAM=ffn,attn,gdn_qkv,gdn_out,attn_out,embed,head; OUTDIR=/tmp/gates/ablate; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --a) A=$2; shift 2;; --b) B=$2; shift 2;; --ref-rows) REF=$2; shift 2;;
    --families) FAM=$2; shift 2;; --outdir) OUTDIR=$2; shift 2;; --sn) SN=$2; shift 2;;
    --keep) KEEP=1; shift;; *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -n "$A" ] && [ -n "$B" ] || { echo "phase2-ablate.sh --a <A.gguf> --b <B.gguf> --ref-rows F" >&2; exit 2; }
mkdir -p "$OUTDIR"

# The families, in the names the containers use. The loop model keeps its physical layers at
# blk.<n>.weights for n in 4..28 and 52..55, so `blk.*.` covers every copy of a role.
roles_of() {
  case "$1" in
    ffn)      echo 'blk.*.ffn_gate.weight,blk.*.ffn_up.weight,blk.*.ffn_down.weight';;
    attn)     echo 'blk.*.attn_q.weight,blk.*.attn_k.weight,blk.*.attn_v.weight';;
    attn_out) echo 'blk.*.attn_output.weight';;
    gdn_qkv)  echo 'blk.*.attn_qkv_gate.weight,blk.*.ssm_beta_alpha.weight';;
    gdn_out)  echo 'blk.*.ssm_out.weight';;
    embed)    echo 'token_embd.weight';;
    head)     echo 'output.weight';;
    *) return 1;;
  esac
}

sum_line() { # one hybrid -> one table row
  local tag=$1 log=$2
  python3 - "$log" <<'PY'
import re, sys
ce = ppl = cont = agree = dce = "n/a"
for ln in open(sys.argv[1]):
    m = re.search(r"G3 mean CE\s+([-0-9.]+) nats\s+ppl\s+([-0-9.]+)", ln)
    if m: ce, ppl = m.group(1), m.group(2)
    m = re.search(r"CE\s+\S+\s+->\s+\S+\s+\(dCE ([-+0-9.]+)", ln)
    if m: dce = m.group(1)
    m = re.search(r"moved argmaxes\s+(\d+), of which\s+(\d+)", ln)
    if m: cont = f"{100.0 * int(m.group(2)) / max(int(m.group(1)), 1):.1f} %"
    m = re.search(r"top-1\s+(\d+)/(\d+)", ln)
    if m: agree = f"{100.0 * int(m.group(1)) / max(int(m.group(2)), 1):.1f} %"
print(f"{dce:>9} {ppl:>9} {agree:>7} {cont:>7}")
PY
}

run() { # base other family-tag out-name
  local base=$1 other=$2 fam=$3 out=$4
  local pat; pat=$(roles_of "$fam") || pat="$fam"  # an unknown family name is a literal pattern: how the null control runs
  "$SN" convert splice --base "$base" --other "$other" --roles "$pat" --out "$out" \
      > "$OUTDIR/$fam.build.log" 2>&1 || { echo "splice failed: see $OUTDIR/$fam.build.log" >&2; return 1; }
  python3 "$ROOT/Tools/score-gate.py" --model "$out" --ref "$REF" --out "$OUTDIR/$fam.score.json" \
      --quiet > "$OUTDIR/$fam.score.log" 2>&1
  [ "$KEEP" = 1 ] || rm -f "$out"
}

TAB="$OUTDIR/table.txt"
{
echo "# G4 per-family splice ablation"
echo "# A = $A"
echo "# B = $B"
echo "# control: base + a pattern matching nothing must reproduce the base exactly (dCE +0.0000)"
printf '%-9s %-12s %9s %9s %7s %7s\n' family direction "dCE nats" "ppl" "top-1" "top-16"
run "$A" "$B" "no-such-thing-xyz" "$OUTDIR/ctrl-a.gguf"
printf '%-9s %-12s %s\n' "(control A)" "(nothing matched)" "$(sum_line a "$OUTDIR/no-such-thing-xyz.score.log")"
run "$B" "$A" "no-such-thing-xyz" "$OUTDIR/ctrl-b.gguf"
printf '%-9s %-12s %s\n' "(control B)" "(nothing matched)" "$(sum_line b "$OUTDIR/no-such-thing-xyz.score.log")"
for f in $(echo "$FAM" | tr ',' ' '); do
  run "$A" "$B" "$f" "$OUTDIR/a-$f.gguf"
  printf '%-9s %-12s %s\n' "$f" "A<-B($f)" "$(sum_line ab "$OUTDIR/$f.score.log")"
  run "$B" "$A" "$f" "$OUTDIR/b-$f.gguf"
  printf '%-9s %-12s %s\n' "$f" "B<-A($f)" "$(sum_line ba "$OUTDIR/$f.score.log")"
done
} | tee "$TAB"
