#!/usr/bin/env python3
"""Compare the plan and the tensor table of two GGUF files.

`Docs/awq-plan.md` phase B asks for two things of a converted image: `sn dump --plan` must produce
the *same 57-row execution plan* as the Q4_K_M file, and `sn dump --tensors` must expose the *same
element counts per role* (§2.1) under different element types. This tool is that comparison, and it
is deliberately unforgiving about the plan and deliberately tolerant about bytes:

  plan     : every metadata key the plan is built from must be equal, and the execution table that
             `sn dump --plan` prints must be byte-identical. A single differing key means the two
             files describe different models, so the comparison stops there.
  tensors  : per role (block indices folded, as in 2.1), element counts must be equal. Types and
             stored bytes are expected to differ, and are reported rather than asserted.

Usage:
  python3 Tools/plan-diff.py A.gguf B.gguf [--sn Engine/target/release/sn] [--bytes]
"""

import argparse
import re
import struct
import subprocess
import sys

# Metadata that only labels the file. Everything else in the KV section feeds `Hyperparams::from_gguf`
# or `plan_gates`, so it has to agree; a new hyperparameter is picked up here automatically.
LABEL_KEYS = {
    "general.name",
    "general.basename",
    "general.size_label",
    "general.type",
    "general.file_type",
    "general.quantization_version",
    "general.quantization.description",
    "general.architecture",
    "general.license",
    "general.tags",
    "general.languages",
    "general.sampling.top_p",
    "general.sampling.temp",
    "sensenova_loop.quantization",
}


def read_gguf(path):
    """(kvs, tensors, data_start) with values as plain Python, compared structurally."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF")
        ver = struct.unpack("<I", f.read(4))[0]
        nt = struct.unpack("<Q", f.read(8))[0]
        nk = struct.unpack("<Q", f.read(8))[0]

        def rstr():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

        def rval(t):
            if t == 0:
                return struct.unpack("<B", f.read(1))[0]
            if t == 1:
                return struct.unpack("<b", f.read(1))[0]
            if t == 2:
                return struct.unpack("<H", f.read(2))[0]
            if t == 3:
                return struct.unpack("<h", f.read(2))[0]
            if t == 4:
                return struct.unpack("<I", f.read(4))[0]
            if t == 5:
                return struct.unpack("<i", f.read(4))[0]
            if t == 6:
                return struct.unpack("<f", f.read(4))[0]
            if t == 7:  # GGUF v3 has no 64-bit integer: 7 is bool, one byte
                return struct.unpack("<B", f.read(1))[0]
            if t == 8:
                return rstr()
            if t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                return [rval(et) for _ in range(struct.unpack("<Q", f.read(8))[0])]
            raise SystemExit(f"{path}: value type {t}")

        kvs = {}
        for _ in range(nk):
            k = rstr()
            kvs[k] = rval(struct.unpack("<I", f.read(4))[0])
        tensors = {}
        for _ in range(nt):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ty = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            tensors[name] = (ne, ty, off)
        end = f.tell()
    return ver, kvs, tensors, (end + 31) // 32 * 32


TYPES = {0: "f32", 1: "f16", 2: "bf16", 3: "q8_0", 8: "q4_0", 9: "q4_1", 10: "q5_0", 11: "q5_1",
         12: "q8_1", 14: "q6_k", 18: "q2_k", 21: "q4_k", 60: "q4_ag128"}


def fold(name):
    """`blk.37.ffn_up.weight` -> `blk.N.ffn_up.weight`: element counts are a property of the role."""
    return re.sub(r"blk\.\d+\.", "blk.N.", name)


def tensor_table(sn, path):
    """`sn dump --tensors` as data: name -> (dims, type, elements, stored bytes). Reading the table
    through the engine, rather than parsing the file again, is the point: the gate is what the engine
    sees."""
    r = subprocess.run([sn, "dump", "--tensors", path], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{path}: {sn} dump --tensors: {r.stderr.strip()}")
    out = {}
    for ln in r.stdout.splitlines():
        m = re.match(r"^(\S+)\s+(\d+)\[([^\]]*)\]\s+(\S+)\s+(\d+)\s+(\d+)", ln)
        if m:
            out[m.group(1)] = (tuple(int(x) for x in m.group(3).split(", ")), int(m.group(2)),
                               m.group(4), int(m.group(5)), int(m.group(6)))
    return out


def plan_table(sn, path):
    """The execution table of `sn dump --plan`: everything after the header block."""
    r = subprocess.run([sn, "dump", "--plan", path], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{path}: {sn} dump --plan: {r.stderr.strip()}")
    lines = r.stdout.splitlines()
    head = [ln for ln in lines if re.match(r"^(model|layers|mHC|widths|rope|executions/token|weights)", ln)]
    body = [ln for ln in lines if re.match(r"^\s+\d+\s", ln)]
    return head, body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--sn", default="Engine/target/release/sn")
    ap.add_argument("--bytes", action="store_true", help="print the per-role byte difference too")
    args = ap.parse_args()

    _, ka, _, _ = read_gguf(args.a)
    _, kb, _, _ = read_gguf(args.b)
    fails = 0

    # 1. plan metadata -----------------------------------------------------------------------------
    keys = sorted(set(ka) | set(kb))
    diff = [k for k in keys if k not in LABEL_KEYS and ka.get(k) != kb.get(k)]
    plan_keys = [k for k in keys if k not in LABEL_KEYS]
    if diff:
        fails += 1
        print(f"FAIL plan metadata: {len(diff)} of {len(plan_keys)} keys differ")
        for k in diff:
            va = repr(ka.get(k))[:70] + ("..." if len(repr(ka.get(k))) > 70 else "")
            vb = repr(kb.get(k))[:70] + ("..." if len(repr(kb.get(k))) > 70 else "")
            print(f"  {k}\n    a: {va}\n    b: {vb}")
    else:
        print(f"plan metadata: {len(plan_keys)} keys equal (labels excluded: "
              f"{', '.join(sorted(set(ka) & set(kb) & LABEL_KEYS))})")

    # 2. the execution table -----------------------------------------------------------------------
    ha, ba = plan_table(args.sn, args.a)
    hb, bb = plan_table(args.sn, args.b)
    if ba != bb:
        fails += 1
        print(f"FAIL execution table: {len(ba)} rows vs {len(bb)} rows")
        for x, y in zip(ba, bb):
            if x != y:
                print(f"  a: {x}\n  b: {y}")
    else:
        print(f"execution table: {len(ba)} rows identical")
    # The `model` and `weights` lines name the file and its element types; everything else in the
    # header is derived from the plan and has to match.
    for x, y in zip(ha, hb):
        if x == y or x.split()[0] in ("model", "weights"):
            continue
        if y.split()[0] != x.split()[0]:
            continue
        fails += 1
        print(f"FAIL plan header: {x}\n                     vs: {y}")

    # 3. element counts per role -------------------------------------------------------------------
    ta2, tb2 = tensor_table(args.sn, args.a), tensor_table(args.sn, args.b)

    def by_role(tensors):
        out = {}
        for name, (ne, nd, ty, n_el, n_bytes) in tensors.items():
            e = out.setdefault(fold(name), {"n": 0, "el": 0, "bytes": 0, "types": set(),
                                            "shapes": set()})
            e["n"] += 1
            e["el"] += n_el
            e["bytes"] += n_bytes
            e["types"].add(ty)
            e["shapes"].add((nd, ne))
        return out

    ra, rb = by_role(ta2), by_role(tb2)
    roles = sorted(set(ra) | set(rb))
    bad = []
    for r in roles:
        a, b = ra.get(r), rb.get(r)
        if a is None or b is None:
            bad.append((r, "present in only one file", a["n"] if a else 0, b["n"] if b else 0))
        elif a["n"] != b["n"] or a["el"] != b["el"] or a["shapes"] != b["shapes"]:
            bad.append((r, "counts", (a["n"], a["el"], sorted(a["shapes"])),
                        (b["n"], b["el"], sorted(b["shapes"]))))
    if bad:
        fails += 1
        print(f"FAIL tensor table: {len(bad)} of {len(roles)} roles differ")
        for r, what, x, y in bad:
            print(f"  {r} ({what})\n    a: {x}\n    b: {y}")
    else:
        print(f"tensor table: {len(roles)} roles, element counts and shapes identical "
              f"({len(ta2)} / {len(tb2)} tensors, "
              f"{sum(x['el'] for x in ra.values()):,} elements)")
        print(f"  stored bytes: {sum(x['bytes'] for x in ra.values()):,} -> "
              f"{sum(x['bytes'] for x in rb.values()):,} "
              f"({100.0 * (sum(x['bytes'] for x in rb.values()) / sum(x['bytes'] for x in ra.values()) - 1):+.2f} %)")

    if args.bytes:
        print(f"\n  {'role':40}{'tensors':>8}{'elements':>14}{'a bytes':>14}{'b bytes':>14}  types")
        for r in roles:
            a, b = ra.get(r), rb.get(r)
            if not a or not b:
                continue
            print(f"  {r:40}{a['n']:>8}{a['el']:>14}{a['bytes']:>14,}{b['bytes']:>14,}"
                  f"  {'/'.join(sorted(a['types']))} -> {'/'.join(sorted(b['types']))}")
    print("\n" + ("PASS" if fails == 0 else f"{fails} checks failed"))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
