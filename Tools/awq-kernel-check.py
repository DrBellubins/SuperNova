#!/usr/bin/env python3
"""awq-plan phase C gate: the *device's* reading of every role's representative tensor.

`Tools/kernel-check.py` is the Phase 4 shape of this gate — take the engine's own scalar reference,
run the device over the checkpoint's real bytes, compare. The same three terms here are:

  1. `sn_dq_q4_ag` (in `phase5.hip`) — a one-thread-per-element, byte-load-only dequantiser of the
     private `q4_ag128` block, with no arithmetic in it to get wrong. `sn gpu dq` runs it over the
     bytes that reached the device (uploaded through `gemm::upload_shapes`, i.e. through the same
     size/offset arithmetic the real weight upload uses).
  2. `sn-core::dq` — the engine's scalar oracle, which (1) is compared against **bit for bit**.
  3. `Tools/awq_ref.py` — the independent oracle: it re-derives the same rows from the HF AWQ
     shards with `w = (q - zp) * f16(scale)` and (2) is compared against it, bit for bit (half a
     step for the self-quantised draft block).

(1) == (2) == (3) over the *same* `(tensor, row)` list is the phase C gate: the device agrees with
the checkpoint about what the bytes mean, before any fast kernel exists to be blamed for a
disagreement. The row list comes from the engine (`sn gpu dq --samples`), so both halves read
exactly the representatives `sn gpu gemm` benches.

Gate (Docs/awq-plan.md 12C):
  * every `MATMUL_ROLES` role the image resolves is covered by both halves;
  * 0 failing rows on either half; every sampled row bit-exact except the draft block's.

Usage:
  Tools/awq-kernel-check.py                          # the phase B image
  Tools/awq-kernel-check.py --model <image> --rows 8
  Tools/awq-kernel-check.py --keep /tmp/awq-dq       # keep the sample list and both outputs
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

DEF_MODEL = "Engine/target/phase-b/SenseNova-Loop-9B-AWQ.gguf"
DEF_HF = "/home/justin/Documents/AI/Models/SenseLoop/awq"


def run(cmd, quiet=False):
    print("+ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)  # noqa: S603 - fixed argv, no shell
    if p.stdout and not quiet:
        sys.stdout.write(p.stdout)
    if p.returncode != 0:
        sys.stderr.write(p.stderr or "")
        sys.exit(f"command failed ({p.returncode}): {' '.join(cmd)}")
    return p.stdout


def canon(role):
    """One spelling of a role for all three tables: `blk.N.`, `blk.56.` and `blk.7.` all fold to
    `blk.#.`, because the coverage the gate asks about is per role, not per block."""
    return re.sub(r"^blk\.[^.]+\.", "blk.#.", role.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--model", default=DEF_MODEL, help="the converted image (awq-plan 12B)")
    ap.add_argument("--hf", default=DEF_HF)
    ap.add_argument("--sn", default="Engine/target/release/sn")
    ap.add_argument("--rows", type=int, default=6, help="rows of each representative to read")
    ap.add_argument("--keep", help="directory for the sample list and both outputs")
    args = ap.parse_args()

    for probe, why in [
        (args.sn, "is not built: cargo build --release"),
    ]:
        if not os.path.exists(probe):
            sys.exit(f"{probe} {why}")
    if not os.path.exists(args.model):
        sys.exit(f"{args.model} does not exist: run `sn convert hf` (Docs/awq-plan.md 12B)")
    images = [f for f in os.listdir("Engine/target/hip") if f.endswith(".fatbin")] if os.path.isdir("Engine/target/hip") else []
    if not images:
        sys.exit("no kernel images in Engine/target/hip: run ./Tools/build-kernels.sh (and keep its output visible)")

    keep = args.keep or tempfile.mkdtemp(prefix="awq-kernel-check-")
    os.makedirs(keep, exist_ok=True)
    samples = os.path.join(keep, "samples.tsv")

    # --- half 1: the device's reading vs the engine's scalar oracle -----------------------------
    dq_out = run([args.sn, "gpu", "dq", "--model", args.model, "--rows", str(args.rows),
                  "--samples", samples], quiet=True)
    with open(os.path.join(keep, "gpu-dq.txt"), "w") as f:
        f.write(dq_out)
    m = re.search(r"^(\d+) rows, (\d+) values, (\d+) roles, (\d+) failing", dq_out, re.M)
    if not m:
        sys.exit("could not read the summary of `sn gpu dq` (see gpu-dq.txt)")
    dq_rows, dq_values, _dq_roles, dq_failing = (int(x) for x in m.groups())
    gate_dq = re.search(r"GATE 12C .*: (PASS|FAIL)", dq_out)
    dev_cov = {canon(r): (int(n), int(v), int(b))
               for r, n, v, b in re.findall(r"^  (\S+)\s+(\d+) rows\s+(\d+) values\s+(\d+) mismatched", dq_out, re.M)}

    # --- what coverage "every role's representative tensor" means, from the engine --------------
    roles_out = run([args.sn, "gpu", "gemm", "--model", args.model, "--roles"], quiet=True)
    with open(os.path.join(keep, "gpu-gemm-roles.txt"), "w") as f:
        f.write(roles_out)
    want = {canon(r) for r in re.findall(r"^  (\S+\.weight)\s+\d+x\d+", roles_out, re.M)}
    resolved = re.search(r"resolved (\d+) of (\d+) MATMUL_ROLES", roles_out)
    if not resolved:
        sys.exit("could not read the role table of `sn gpu gemm --roles`")

    # --- half 2: the engine's scalar oracle vs the checkpoint -----------------------------------
    ref_out = run([sys.executable, "Tools/awq_ref.py", "--image", args.model, "--hf", args.hf,
                   "--sn", args.sn, "--samples-file", samples, "--min-samples", "1", "--json"], quiet=True)
    with open(os.path.join(keep, "awq-ref.txt"), "w") as f:
        f.write(ref_out)
    j = None
    for line in ref_out.splitlines():
        if line.startswith("{"):
            j = json.loads(line)
    if j is None:
        sys.exit("awq_ref.py printed no summary (see awq-ref.txt)")
    ref_cov = {canon(r): (int(n), f"{ok}/{tot}", int(k))
               for r, n, k, ok, tot in re.findall(r"^  (\S+)\s+(\d+) rows\s+(\d+) values each\s+(\d+)/(\d+) ok", ref_out, re.M)}

    # --- the merged report ---------------------------------------------------------------------
    print(f"\ndevice (`sn_dq_q4_ag`, {dq_rows} rows / {dq_values} values) vs sn_core::dq, and")
    print(f"sn_core::dq vs the HF checkpoint (`Tools/awq_ref.py`, {j['samples']} samples):")
    print(f"  {'role':<40} {'dq rows':>8} {'values':>9} {'bad':>4}   {'ref rows':>9} {'exact':>7}   verdict")
    bad_roles = []
    for role in sorted(want):
        d = dev_cov.get(role)
        r = ref_cov.get(role)
        ok = d is not None and r is not None and d[2] == 0 and r[1].split("/")[0] == r[1].split("/")[1]
        if not ok:
            bad_roles.append(role)
        print(f"  {role:<40} {(d[0] if d else 0):>8} {(d[1] if d else 0):>9} {(d[2] if d else 0):>4}"
              f"   {(r[0] if r else 0):>9} {(r[1] if r else '-'):>7}   {'ok' if ok else 'MISSING/FAIL'}")
    extra = sorted(set(dev_cov) - want)
    for role in extra:
        d, r = dev_cov[role], ref_cov.get(role)
        print(f"  {role:<40} {d[0]:>8} {d[1]:>9} {d[2]:>4}   {(r[0] if r else 0):>9} {(r[1] if r else '-'):>7}   (variant/duplicate)")

    failing = dq_failing + j["failing"] + len(bad_roles)
    print(f"\nroles the image resolves: {len(want)} ({resolved.group(0)})")
    print(f"device half: {dq_rows} rows, {dq_values} values, {dq_failing} failing -> {gate_dq.group(1)}")
    print(f"oracle half: {j['samples']} samples, {j['exact']} bit-exact, {j['nearest']} within half a step "
          f"(self-quantised draft), {j['failing']} failing")
    print(f"roles missing from a half: {', '.join(bad_roles) if bad_roles else 'none'}")
    print(f"GATE 12C (device == scalar oracle == checkpoint over every role's representative): "
          f"{'PASS' if failing == 0 else 'FAIL'}")
    if not args.keep:
        print(f"(artifacts in {keep})")
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
