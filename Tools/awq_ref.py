#!/usr/bin/env python3
"""The AWQ dequantisation oracle, and the gate that compares it with `sn deq`.

`Docs/awq-plan.md` 1.2 established the checkpoint's encoding by measuring it; this tool is that
measurement written down as a checker. For a list of (engine tensor, row) samples it

  1. reads the HF AWQ tensors out of the safetensors shards (stdlib only),
  2. reconstructs the row with `w = (q - zp) * f16(scale)` for the `gemm` packing, or the same
     formula over the `row_major` packing for the embedding, or the bf16 widening for the tensors
     AWQ leaves unquantized, and
  3. asks the engine for the same row through `sn deq --model <image>` and compares.

For every tensor that came from AWQ the comparison is *equality*, not a tolerance: the image re-encodes
the checkpoint's groups without re-quantizing them, and the f32 arithmetic `(q - zp) * s` is exact for
4-bit integers times an f16 scale, so the two rows must agree bit for bit.

The draft block is the exception. It ships BF16 and is self-quantized into the same block format
(awq-plan 10), which is lossy by construction, so its rows are checked for *nearest code*: every
value must be within half a step of the checkpoint's, which catches a broken encoder without
pretending it is exact.

Usage:
  python3 Tools/awq_ref.py --image Engine/target/phase-b/SenseNova-Loop-9B-AWQ.gguf \
      [--hf /home/justin/Documents/AI/Models/SenseLoop/awq] [--sn Engine/target/release/sn]
      [--samples 64] [--json]
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

GROUP = 128  # quantization_config.group_size, and q4_ag128's block


# ---------------------------------------------------------------------------------------------
# The two files.

def st_headers(d):
    """{name: (dtype, shape, (lo, hi))} over every shard, plus {name: path}."""
    out, where = {}, {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".safetensors"):
            continue
        p = os.path.join(d, fn)
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        for k, v in h.items():
            out[k] = (v["dtype"], v["shape"], tuple(v["data_offsets"]))
            where[k] = p
    return out, where


class Reader:
    """Reads one tensor at a time out of the shards. The sampled tensors are at most a few tens of
    MB, and keeping more than one at a time would only waste RAM."""

    def __init__(self, headers, where):
        self.h, self.w = headers, where
        self.cache = {}
        self.hdrlen = {}

    def _hdrlen(self, path):
        if path not in self.hdrlen:
            self.hdrlen[path] = 8 + struct.unpack("<Q", pread(path, 0, 8))[0]
        return self.hdrlen[path]

    def read(self, name):
        if name in self.cache:
            return self.cache[name]
        dtype, shape, (lo, hi) = self.h[name]
        path = self.w[name]
        b = pread(path, self._hdrlen(path) + lo, hi - lo)
        self.cache = {name: (b, dtype, shape)}
        return b, dtype, shape


def pread(path, off, n):
    with open(path, "rb") as f:
        f.seek(off)
        return f.read(n)


def f16_to_f32(bits):
    """Half to float, the same expansion `sn-core::dq::f16_to_f32` documents."""
    s = -1.0 if (bits >> 15) & 1 else 1.0
    e = (bits >> 10) & 0x1F
    m = bits & 0x3FF
    if e == 0:
        return s * (m / 1024.0) * 2.0 ** -14
    if e == 0x1F:
        return s * float("inf") if m == 0 else float("nan")
    return s * (1.0 + m / 1024.0) * 2.0 ** (e - 15)


def bf16_to_f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


# ---------------------------------------------------------------------------------------------
# The name map (awq-plan 1.3), written independently of the Rust converter on purpose: if the two
# disagree about where a role's bytes come from, that is exactly what this gate should catch.

TRUNK = "model.language_model.layers"


def hf_sources(name, hf_dir):
    """(kind, [source tensor names]) for an engine tensor name."""
    mtp = name.startswith("blk.56.")
    if mtp:
        return ("mtp-bf16", [])
    if name == "token_embd.weight":
        return ("awq-row-major", ["model.language_model.embed_tokens." + s
                                  for s in ("qweight", "qzeros", "scales")])
    if name == "output.weight":
        return ("awq-gemm", ["lm_head." + s for s in ("qweight", "qzeros", "scales")])
    if name == "output_norm.weight":
        return ("plain", ["model.language_model.norm.weight"])
    blk, role = name[len("blk."):].split(".", 1)
    # blk.<n> with n >= 52 is physical n - 24 in the checkpoint's numbering (awq-plan 4.1).
    slot = int(blk)
    slot = slot - 24 if slot >= 52 else slot
    # engine role as spelled in the image -> checkpoint module
    sfx = {
        "attn_norm.weight": "input_layernorm",
        "post_attention_norm.weight": "post_attention_layernorm",
        "attn_q.weight": "self_attn.q_proj",
        "attn_k.weight": "self_attn.k_proj",
        "attn_v.weight": "self_attn.v_proj",
        "attn_output.weight": "self_attn.o_proj",
        "attn_q_norm.weight": "self_attn.q_norm",
        "attn_k_norm.weight": "self_attn.k_norm",
        "ssm_out.weight": "linear_attn.out_proj",
        "ssm_norm.weight": "linear_attn.norm",
        "ssm_conv1d.weight": "linear_attn.conv1d",
        "hc_attn_fn.weight": "mhc_attn",
        "hc_ffn_fn.weight": "mhc_ffn",
        "ffn_gate.weight": "mlp.gate_proj",
        "ffn_up.weight": "mlp.up_proj",
        "ffn_down.weight": "mlp.down_proj",
    }
    if role in sfx:
        base = f"{TRUNK}.{slot}.{sfx[role]}"
        if f"{base}.qweight" in (hf_dir or {}):
            return ("awq-gemm", [base + "." + s for s in ("qweight", "qzeros", "scales")])
        return ("plain", [base + ".weight"])
    if role == "attn_qkv_gate.weight":
        parts = [f"{TRUNK}.{slot}.linear_attn.in_proj_qkv", f"{TRUNK}.{slot}.linear_attn.in_proj_z"]
        return ("awq-gemm-cat", [p + "." + s for p in parts for s in ("qweight", "qzeros", "scales")])
    if role == "ssm_beta_alpha.weight":
        parts = [f"{TRUNK}.{slot}.linear_attn.in_proj_a", f"{TRUNK}.{slot}.linear_attn.in_proj_b"]
        return ("plain-cat", [p + ".weight" for p in parts])
    if role == "ssm_a":
        return ("plain", [f"{TRUNK}.{slot}.linear_attn.A_log"])
    if role == "ssm_dt.bias":
        return ("plain", [f"{TRUNK}.{slot}.linear_attn.dt_bias"])
    raise KeyError(f"no HF source for {name}")


# ---------------------------------------------------------------------------------------------
# Reconstructing a row.

def expected_gemm(reader, srcs, row, k):
    """One row of a `gemm`-packed weight (awq-plan 1.2a): qweight [k, n/8], qzeros [G, n/8],
    scales [G, n], nibbles LSB-first inside each i32. `row` is the source's *own* output index:
    for a fused pair the caller passes the row relative to the part that holds it."""
    qwb, _, qws = reader.read(srcs[0])
    qzb, _, qzs = reader.read(srcs[1])
    scb, _, scs = reader.read(srcs[2])
    n = scs[1]
    out = [0.0] * k
    words = n // 8
    for ki in range(k):
        w = struct.unpack_from("<I", qwb, (ki * words + row // 8) * 4)[0]
        q = (w >> (4 * (row % 8))) & 0xF
        g = ki // GROUP
        zi = struct.unpack_from("<I", qzb, (g * words + row // 8) * 4)[0]
        zp = (zi >> (4 * (row % 8))) & 0xF
        s = f16_to_f32(struct.unpack_from("<H", scb, (g * n + row) * 2)[0])
        out[ki] = (q - zp) * s
    return out


def expected_row_major(reader, srcs, row, k):
    """One row of the `row_major` embedding (awq-plan 1.2b): qweight [n, k/8], qzeros [n, G/8],
    scales [n, G]."""
    qwb, _, _ = reader.read(srcs[0])
    qzb, _, _ = reader.read(srcs[1])
    scb, _, scs = reader.read(srcs[2])
    out = [0.0] * k
    for ki in range(k):
        q = struct.unpack_from("<B", qwb, row * (k // 2) + ki // 2)[0]
        q = q & 0xF if ki % 2 == 0 else q >> 4
        g = ki // GROUP
        zi = struct.unpack_from("<I", qzb, (row * ((scs[1] + 7) // 8) + g // 8) * 4)[0]
        zp = (zi >> (4 * (g % 8))) & 0xF
        s = f16_to_f32(struct.unpack_from("<H", scb, (row * scs[1] + g) * 2)[0])
        out[ki] = (q - zp) * s
    return out


def expected_plain(reader, srcs, row, k):
    """A bf16/f32 tensor widened to f32. `row` walks the output dimension, which is the first
    dimension of the torch shape (and the contiguous one in the engine's layout); with two sources
    the rows concatenate in order, which is how the engine stores a fused pair."""
    out = []
    for src in srcs:
        b, dtype, shape = reader.read(src)
        n_out = shape[0]
        if row >= n_out:
            row -= n_out
            continue
        # a fused pair stores its rows back to back, so the row lives in exactly one source
        esz = {"BF16": 2, "F32": 4, "F16": 2}[dtype]
        base = row * k * esz
        for i in range(k):
            if dtype == "BF16":
                out.append(bf16_to_f32(struct.unpack_from("<H", b, base + i * 2)[0]))
            elif dtype == "F32":
                out.append(struct.unpack_from("<f", b, base + i * 4)[0])
            elif dtype == "F16":
                out.append(f16_to_f32(struct.unpack_from("<H", b, base + i * 2)[0]))
            else:
                raise SystemExit(f"{src}: dtype {dtype} not handled by the oracle")
    return out


# ---------------------------------------------------------------------------------------------
# The image, for the self-quantised draft block.

class Image:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            assert f.read(4) == b"GGUF"
            f.read(4)
            nt = struct.unpack("<Q", f.read(8))[0]
            nk = struct.unpack("<Q", f.read(8))[0]

            def rstr():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n)

            def rval(t):
                if t in (0, 1, 7):
                    f.read(1)
                elif t in (2, 3):
                    f.read(2)
                elif t in (4, 5, 6):
                    f.read(4)
                elif t == 8:
                    rstr()
                elif t == 9:
                    et = struct.unpack("<I", f.read(4))[0]
                    for _ in range(struct.unpack("<Q", f.read(8))[0]):
                        rval(et)
                else:
                    f.read(8)

            for _ in range(nk):
                rstr()
                rval(struct.unpack("<I", f.read(4))[0])
            self.tensors = {}
            for _ in range(nt):
                name = rstr().decode()
                nd = struct.unpack("<I", f.read(4))[0]
                ne = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
                ty = struct.unpack("<I", f.read(4))[0]
                off = struct.unpack("<Q", f.read(8))[0]
                self.tensors[name] = (ne, ty, off)
            self.data_start = None
            # data_start is the aligned end of the header; recover it from the first tensor's file
            # position, which is what `sn` reports as `data section` too.
            first = min(t[2] for t in self.tensors.values())
            self.data_start = None
            self.first_off = first

    def row(self, name, row):
        """The raw q4_ag128 bytes of output row `row` (k/128 blocks of 67 bytes)."""
        ne, ty, off = self.tensors[name]
        assert ty == 60, f"{name}: type {ty} is not q4_ag128"
        pos = self.data_start + off + row * (ne[0] // GROUP) * 67
        return pread(self.path, pos, (ne[0] // GROUP) * 67)

    def f32_row(self, name, row):
        """The raw f32 of output row `row`. `sn deq` refuses 1-D tensors, and the norm/vector
        tensors are 1-D in exactly the way the Q4_K_M file stores them, so they are read here."""
        ne, ty, off = self.tensors[name]
        assert ty == 0, f"{name}: type {ty} is not f32"
        k = ne[0]
        pos = self.data_start + off + row * k * 4
        return [struct.unpack_from("<f", pread(self.path, pos, k * 4), i * 4)[0] for i in range(k)]


def image_data_start(path):
    """GGUF's `data_start`, the aligned offset the tensor offsets are relative to."""
    with open(path, "rb") as f:
        f.read(8)
        nt = struct.unpack("<Q", f.read(8))[0]
        nk = struct.unpack("<Q", f.read(8))[0]

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)

        def rval(t):
            if t in (0, 1, 7):
                f.read(1)
            elif t in (2, 3):
                f.read(2)
            elif t in (4, 5, 6):
                f.read(4)
            elif t == 8:
                rstr()
            elif t == 9:
                et = struct.unpack("<I", f.read(4))[0]
                for _ in range(struct.unpack("<Q", f.read(8))[0]):
                    rval(et)
            else:
                f.read(8)

        for _ in range(nk):
            rstr()
            rval(struct.unpack("<I", f.read(4))[0])
        for _ in range(nt):
            rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            f.read(8 * nd)
            f.read(4)
            f.read(8)
        end = f.tell()
        return (end + 31) // 32 * 32


# ---------------------------------------------------------------------------------------------
# The samples.

# (role template, block slots to sample, rows within the tensor). The slots cover a pre-loop block,
# an mHC/loop block, a `blk.52..55` block and the draft block, because those are the four ways a
# weight can be addressed.
GDN_SLOTS = [0, 4, 52, 54]      # GDN blocks, in GGUF spelling (52..55 are physical 28..31)
ATTN_SLOTS = [3, 7, 55]         # full-attention blocks (55 is physical 31)
MHC_SLOTS = [4, 27]             # inside the mHC range, which is also the loop body
ANY_SLOTS = [0, 3, 27, 52]
ROLES = [
    ("blk.{b}.attn_qkv_gate.weight", GDN_SLOTS, [0, 1, 4097, 8193, 12287]),
    ("blk.{b}.attn_q.weight", ATTN_SLOTS, [0, 4096, 8191]),
    ("blk.{b}.attn_k.weight", ATTN_SLOTS, [0, 1023]),
    ("blk.{b}.attn_v.weight", ATTN_SLOTS, [0, 1023]),
    ("blk.{b}.attn_output.weight", ATTN_SLOTS, [0, 2048, 4095]),
    ("blk.{b}.ssm_out.weight", GDN_SLOTS, [0, 2048, 4095]),
    ("blk.{b}.ssm_beta_alpha.weight", GDN_SLOTS, [0, 32, 63]),
    ("blk.{b}.ssm_conv1d.weight", GDN_SLOTS, [0, 4096, 8191]),
    ("blk.{b}.ffn_gate.weight", ANY_SLOTS, [0, 6144, 12287]),
    ("blk.{b}.ffn_up.weight", ANY_SLOTS, [0, 6144, 12287]),
    ("blk.{b}.ffn_down.weight", ANY_SLOTS, [0, 2048, 4095]),
    ("blk.{b}.hc_attn_fn.weight", MHC_SLOTS, [0, 7]),
    ("blk.{b}.hc_ffn_fn.weight", MHC_SLOTS, [0, 7]),
    ("blk.{b}.attn_q_norm.weight", ATTN_SLOTS, [0]),
    ("blk.{b}.attn_k_norm.weight", ATTN_SLOTS, [0]),
    ("blk.{b}.attn_norm.weight", ANY_SLOTS, [0]),
    ("blk.{b}.post_attention_norm.weight", ANY_SLOTS, [0]),
    ("blk.{b}.ssm_norm.weight", GDN_SLOTS, [0]),
    ("token_embd.weight", [None], [0, 1, 100000, 248043, 248319]),
    ("output.weight", [None], [0, 1, 124000, 248319]),
    ("output_norm.weight", [None], [0]),
    ("blk.56.attn_q.weight", [56], [0, 8191]),
    ("blk.56.attn_k.weight", [56], [0]),
    ("blk.56.attn_v.weight", [56], [0]),
    ("blk.56.attn_output.weight", [56], [0]),
    ("blk.56.ffn_gate.weight", [56], [0, 12287]),
    ("blk.56.ffn_down.weight", [56], [0, 4095]),
    ("blk.56.nextn.eh_proj.weight", [56], [0, 4095]),
]


def mtp_name(engine_name):
    """`blk.56.<role>` as the draft checkpoint spells it (§1.3)."""
    role = engine_name[len("blk.56."):]
    mod = {
        "attn_norm.weight": "layers.0.input_layernorm.weight",
        "post_attention_norm.weight": "layers.0.post_attention_layernorm.weight",
        "attn_q.weight": "layers.0.self_attn.q_proj.weight",
        "attn_k.weight": "layers.0.self_attn.k_proj.weight",
        "attn_v.weight": "layers.0.self_attn.v_proj.weight",
        "attn_output.weight": "layers.0.self_attn.o_proj.weight",
        "attn_q_norm.weight": "layers.0.self_attn.q_norm.weight",
        "attn_k_norm.weight": "layers.0.self_attn.k_norm.weight",
        "ffn_gate.weight": "layers.0.mlp.gate_proj.weight",
        "ffn_up.weight": "layers.0.mlp.up_proj.weight",
        "ffn_down.weight": "layers.0.mlp.down_proj.weight",
        "nextn.eh_proj.weight": "fc.weight",
        "nextn.enorm.weight": "pre_fc_norm_embedding.weight",
        "nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
        "nextn.shared_head_norm.weight": "main_norm.weight",
    }
    return "mtp." + mod[role]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--hf", default="/home/justin/Documents/AI/Models/SenseLoop/awq")
    ap.add_argument("--sn", default="Engine/target/release/sn")
    ap.add_argument("--samples", type=int, default=0, help="cap the sample list (default: all)")
    ap.add_argument("--samples-file",
                    help="read '<tensor> <row>' pairs from a file (what `sn gpu dq --samples` writes) "
                         "instead of the built-in ROLES list, so this oracle can be run over exactly "
                         "the representatives the device gate read")
    ap.add_argument("--min-samples", type=int, default=40)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    headers, where = st_headers(args.hf)
    # The draft block is a separate checkpoint in the same family; its tensor names already carry
    # the `mtp.` prefix, so merging the two tables is enough.
    mh, mw = st_headers(os.path.join(args.hf, "mtp"))
    headers.update(mh)
    where.update(mw)
    reader = Reader(headers, where)
    img = Image(args.image)
    img.data_start = image_data_start(args.image)
    tmp = tempfile.mkdtemp(prefix="awq-ref-")

    samples = []
    if args.samples_file:
        # The device gate (`sn gpu dq`, awq-plan 12C) writes the list it read; running the oracle
        # over the same list is what makes "device == scalar oracle == checkpoint" a chain rather
        # than two unrelated samples.
        with open(args.samples_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                name, row = line.split()
                ne = img.tensors.get(name)
                if ne is None:
                    raise SystemExit(f"{args.image}: has no tensor {name}")
                samples.append((name, int(row)))
    else:
        for tpl, slots, rows in ROLES:
            for b in slots:
                name = tpl.format(b=b) if b is not None else tpl
                ne = img.tensors.get(name)
                if ne is None:
                    raise SystemExit(f"{args.image}: has no tensor {name}")
                n_rows = ne[0][1] if len(ne[0]) > 1 else 1
                for r in rows:
                    if r < n_rows:
                        samples.append((name, r))
    if args.samples:
        samples = samples[: args.samples]
    if len(samples) < args.min_samples:
        raise SystemExit(f"only {len(samples)} samples, the gate asks for {args.min_samples}")

    rows_out, bad = [], 0
    for name, row in samples:
        kind, srcs = hf_sources(name, headers)
        ne, ty, _ = img.tensors[name]
        k = ne[0]
        want = None
        if kind == "awq-gemm":
            want, via = expected_gemm(reader, srcs, row, k), "sn deq"
        elif kind == "awq-gemm-cat":
            # Fused along the output dimension: a row belongs wholly to one of the two parts.
            n0 = headers[srcs[2]][1][1]  # scales shape [G, n] of the first part
            want = expected_gemm(reader, srcs[0:3], row, k) if row < n0 else \
                expected_gemm(reader, srcs[3:6], row - n0, k)
            via = "sn deq"
        elif kind == "awq-row-major":
            want, via = expected_row_major(reader, srcs, row, k), "sn deq"
        elif kind in ("plain", "plain-cat"):
            # f32 in the image: compare the stored bytes against the widened checkpoint.
            want, via = expected_plain(reader, srcs, row, k), "image bytes"
        elif kind == "mtp-bf16":
            want = expected_plain(reader, [mtp_name(name)], row, k)
            via = "half-step" if ty == 60 else "image bytes"
        else:
            raise SystemExit(f"unknown kind {kind}")

        if via == "sn deq":
            out = os.path.join(tmp, "row.txt")
            r = subprocess.run(
                [args.sn, "deq", "--model", args.image, "--tensor", name, "--row", str(row),
                 "--out", out],
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                print(f"FAIL {name} row {row}: sn deq: {r.stderr.strip()}")
                bad += 1
                continue
            got = [float(x) for line in open(out) if not line.startswith("#") for x in line.split()]
            if len(got) != k:
                print(f"FAIL {name} row {row}: engine returned {len(got)} values, expected {k}")
                bad += 1
                continue
        elif via == "image bytes":
            got = img.f32_row(name, row)
        else:
            got = None  # decoded from the block below

        if got is not None:
            # "to the bit": both sides are f32, so the test is that the two 32-bit patterns agree.
            # Comparing the floats numerically would report the ninth decimal digit of a printed
            # value as a mismatch, which is not a mismatch.
            worst = max(abs(a - b) for a, b in zip(got, want))
            ok = all(struct.pack("<f", a) == struct.pack("<f", b) for a, b in zip(got, want))
            rows_out.append((name, row, k, "exact" if ok else "DIFF", worst, via))
            if not ok:
                bad += 1
            continue

        # The draft block is self-quantised: every value must be the nearest code, within half a
        # step of the checkpoint's bf16 value.
        worst_step, worst_err = 0.0, 0.0
        raw = img.row(name, row)
        for ki in range(k):
            g, i = ki // GROUP, ki % GROUP
            b = raw[g * 67:]
            sc = f16_to_f32(struct.unpack_from("<H", b, 64)[0])
            nib = b[i // 2] & 0xF if i % 2 == 0 else b[i // 2] >> 4
            worst_err = max(worst_err, abs(want[ki] - (nib - b[66]) * sc))
            worst_step = max(worst_step, sc)
        ok = worst_err <= 0.5 * worst_step
        rows_out.append((name, row, k, "nearest" if ok else "DIFF", worst_err, via))
        if not ok:
            bad += 1


    for name, row, k, verdict, worst, via in rows_out:
        print(f"  {verdict:8} {name:44} row {row:<7} {k:>6} values  via {via:11}"
              f"  worst |diff| {worst:.3e}")
    # Coverage, in the same folded form `Docs/awq-plan.md` 2.1 counts roles in: an element count per
    # role is one check, not 400, and the gate is about the roles.
    covered = {}
    for name, _row, k, verdict, _w, _via in rows_out:
        folded = "".join("#" if c.isdigit() else c for c in name)
        covered.setdefault(folded, [0, 0, k])
        covered[folded][0] += 1
        covered[folded][1] += 1 if verdict != "DIFF" else 0
    print(f"\nroles covered: {len(covered)}")
    for role in sorted(covered):
        n, ok, k = covered[role]
        print(f"  {role:44} {n:>3} rows  {k:>6} values each  {ok}/{n} ok")

    n_exact = sum(1 for r in rows_out if r[3] == "exact")
    n_near = sum(1 for r in rows_out if r[3] == "nearest")
    print(f"\n{len(rows_out)} samples: {n_exact} bit-exact, {n_near} within half a step "
          f"(self-quantised draft), {bad} failing")
    if args.json:
        print(json.dumps({"samples": len(rows_out), "exact": n_exact, "nearest": n_near,
                          "failing": bad}))
    return 1 if bad or len(rows_out) < args.min_samples else 0


if __name__ == "__main__":
    sys.exit(main())
