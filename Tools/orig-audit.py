#!/usr/bin/env python3
"""Ground-truth audit: the bf16 checkpoint vs the AWQ release vs the Q4_K_M GGUF.

Why this file exists
-------------------
`awq-plan.md` 11/12E left one question with two competing answers: the AWQ image is incoherent
(ppl 2.2e6 vs the GGUF reference's 9.77), and either (a) the AWQ *release* is not the same weights as
the bf16 checkpoint (folds / re-scaling we cannot undo), or (b) our bridge applies the wrong
convention. Artifact-vs-artifact comparison can only infer one from the other. The bf16 checkpoint
(`.../SenseLoop/orig`, the source both releases claim to derive from) settles it directly: for every
quantised module we can ask, and answer,

  is `dequant(artifact)` a 4-bit rounding of the bf16 truth?

The statistic that answers it is **lattice fit**. Every 4-bit format here is a 16-code affine lattice
inside a group - AWQ group 128 with a zero point, GGML Q4_K 16 codes per 32-element sub-block, Q6_K 64
codes per 16 elements - so after removing the scale the truth must sit within half a step of the grid
AWQ chose. A different checkpoint, or a re-parameterisation, has no reason to lie on that grid, so
`frac <= 0.5 steps` is a gate with no tolerance to fudge and no scale to choose. For AWQ the step is
read from the stored `scales` (exact); for GGML it is inferred from the sub-block span (see `steps`).

The same pass yields the **per-input-channel** best-fit scale of a projection, which is the fingerprint
AWQ leaves behind: AWQ replaces W with W*diag(alpha) and feeds the module X*diag(1/alpha), where alpha
comes from activations - so the norm in front of the module must carry `1/alpha` too. Measuring alpha
from the weights and independently from the norm ratio, then asking whether the two vectors agree, is
the decisive test of "internally consistent release" vs "broken release", and it is exactly what our
norm-convention code (`hf::norm_job`, `SN_NORM_RULE`) assumes about the file.

Why it fits in 15 GiB of RAM (checkpoint 18 GiB, GPU 8 GiB)
-----------------------------------------------------------
Nothing here runs the model and no tensor is ever fully materialised: we walk the output rows of one
module at a time in `--chunk` slices (512 rows x 12288 f32 = 25 MB per side) and read only those rows
out of the shards / the GGUF. Accumulators are O(k) and O(n). Peak RSS is a few hundred MB; the 2 GiB
`embed_tokens` is streamed the same way and only touched by `--roles embed`.

Modes
-----
  map      which checkpoint layer each gguf `blk.N` really is (matched on unquantised f32 tensors)
  weights  lattice fit + scale fingerprint, per role per layer, for both artifacts vs the truth
           (`--ref-gguf` swaps the truth to another GGUF: artifact-vs-artifact, or artifact-vs-itself
           as the null control that must report corr 1.0 and 100 % within half a step)
  norms    the 1-D norms: does the gguf use +1 / negate, and does the awq file agree with the truth
  fold     alpha-from-weights vs alpha-from-norm, per layer, and their correlation
"""
import argparse
import json
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dequant_ref import (GGUF_TYPE_F16, GGUF_TYPE_F32, GGUF_TYPE_Q4_K, GGUF_TYPE_Q6_K, Q4K_BYTES,
                         Q6K_BYTES, deq_q4k_np, deq_q6k_np, f16_np, read_header)

# The uniform 128-block format this repository produces (`dq.rs`: value = (code - zp) * scale, the
# scale f16 at byte 64, the zero point a u8 at byte 66, 128 codes low-nibble-first in k order). It is
# transcribed here rather than trusted: the lattice verdict on a `q4_ag128` image is the thing the
# whole gate rests on.
GGUF_TYPE_Q4_AG128 = 60  # `qtypes::ty::Q4_AG128`; 255/254 are general.file_type ids, not element types
Q4AG_BYTES = 67
Q4AG_BLOCK = 128

TRUNK = "model.language_model.layers"
AWQ_GROUP = 128  # quantization_config.group_size, and q4_ag128's block

# short role -> (gguf tensor suffix, [(hf module, rows this module owns inside that gguf tensor)]).
# The gguf fuses two modules per role in a GDN block, so stating the row ranges is what keeps the
# comparison honest: a comparison made at a guessed row offset proves nothing.
ROLES = {
    # short role -> (gguf tensor suffix, [(hf module, rows it owns, its base row inside the gguf
    # tensor)]). The gguf fuses two modules per GDN role, so stating the row ranges is what keeps the
    # comparison honest: a comparison made at a guessed row offset proves nothing. The bases and the
    # order are measured, not assumed: `in_proj_z` lives at 8192 (it scored corr 0.0008 until it
    # moved there), and `ssm_beta_alpha` is [beta | alpha] = [in_proj_b ; in_proj_a], which is how
    # llama.cpp's converter fuses it (conversion/qwen.py's SSM_BETA_ALPHA_CAT, "ssm_beta | ssm_alpha")
    # and where the source says its rows are.
    "q_proj":      ("attn_q.weight",         [("self_attn.q_proj", 4096, 0)]),
    "k_proj":      ("attn_k.weight",         [("self_attn.k_proj", 1024, 0)]),
    "v_proj":      ("attn_v.weight",         [("self_attn.v_proj", 1024, 0)]),
    "o_proj":      ("attn_output.weight",    [("self_attn.o_proj", 4096, 0)]),
    "gate":        ("ffn_gate.weight",       [("mlp.gate_proj", 12288, 0)]),
    "up":          ("ffn_up.weight",         [("mlp.up_proj", 12288, 0)]),
    "down":        ("ffn_down.weight",       [("mlp.down_proj", 4096, 0)]),
    "in_proj_qkv": ("attn_qkv_gate.weight",  [("linear_attn.in_proj_qkv", 8192, 0)]),
    "in_proj_z":   ("attn_qkv_gate.weight",  [("linear_attn.in_proj_z", 4096, 8192)]),
    "ssm_out":     ("ssm_out.weight",        [("linear_attn.out_proj", 4096, 0)]),
    "beta_alpha":  ("ssm_beta_alpha.weight", [("linear_attn.in_proj_b", 32, 0),
                                              ("linear_attn.in_proj_a", 32, 32)]),
}
NORMS = {  # gguf/engine name -> hf module
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attention_layernorm",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "ssm_norm": "linear_attn.norm",
}
PLAIN = {  # f32, never quantised, in both artifacts: the right tensors to identify blocks with
    "ssm_a": ("linear_attn.A_log", 32),
    "ssm_dt": ("linear_attn.dt_bias", 32),
}


# ------------------------------------------------------------------------------- file plumbing

def st_index(d):
    """name -> (dtype, shape, path, abs_offset, nbytes) over every shard of a HF directory."""
    out = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".safetensors"):
            continue
        p = os.path.join(d, fn)
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        hdrlen = 8 + n
        for k, v in h.items():
            lo, hi = v["data_offsets"]
            out[k] = (v["dtype"], list(v["shape"]), p, hdrlen + lo, hi - lo)
    return out


def bf16_rows(path, base, k, r0, r1):
    """Rows [r0, r1) of a row-major bf16 [n, k] tensor, as f32, without reading the rest of it."""
    with open(path, "rb") as f:
        f.seek(base + r0 * k * 2)
        raw = f.read((r1 - r0) * k * 2)
    u = np.frombuffer(raw, dtype=np.uint16).reshape(r1 - r0, k)
    return (u.astype(np.uint32) << 16).view(np.float32)


def hf_vec(index, name):
    """A 1-D tensor (bf16 or f32) from a HF directory as f32."""
    dtype, shape, path, off, nbytes = index[name]
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(nbytes)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).copy()
    if dtype == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16)
        return (u.astype(np.uint32) << 16).view(np.float32).copy()
    if dtype == "F16":
        return f16_np(np.frombuffer(raw, dtype=np.uint16)).copy()
    raise SystemExit(f"{name}: dtype {dtype} not handled")


def mmap_np(path, off, dtype, shape):
    """A lazily paged view of one tensor.

    The dtype view has to be taken through a uint8 window: `np.memmap(dtype=..., offset=bytes)`
    requires the offset to be a multiple of the item size, and a safetensors header length is
    `8 + len(json)` - not a multiple of 4 in general - so passing the byte offset to a uint32 memmap
    silently truncates it and decodes the wrong words.
    """
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=0)
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return raw[off:off + n].view(dtype).reshape(shape)


class Awq:
    """Decodes the `gemm` packing (awq-plan 1.2a) for a slice of output channels.

    qweight [k, n/8] u32 (nibbles LSB-first), qzeros [k/128, n/8] u32, scales [k/128, n] f16.
    The logical weight is [n, k], so the decode transposes on the way out. `steps` is returned at
    group resolution ([chunk, k/128]) because the lattice spacing is constant within a group.
    """

    def __init__(self, index):
        self.idx = index

    def module(self, layer, mod):
        p = f"{TRUNK}.{layer}.{mod}"
        need = [self.idx.get(f"{p}.{x}") for x in ("qweight", "qzeros", "scales")]
        return p if all(need) else None

    def cols(self, p, n0, n1):
        qd, qs, qp, qo, _ = self.idx[f"{p}.qweight"]
        _, _, zp_, zo, _ = self.idx[f"{p}.qzeros"]
        _, ss, sp, so, _ = self.idx[f"{p}.scales"]
        k, n = qs[0], ss[1]
        assert n0 % 8 == 0 and n1 % 8 == 0, "chunk must land on nibble-word boundaries"
        c0, c1 = n0 // 8, n1 // 8

        def nibbles(path, off, shape):
            return np.asarray(mmap_np(path, off, np.uint32, shape)[:, c0:c1])

        words = nibbles(qp, qo, (k, n // 8))
        cw = c1 - c0
        q = np.empty((k, cw * 8), dtype=np.float32)
        zq = np.empty((k // AWQ_GROUP, cw * 8), dtype=np.float32)
        zwords = nibbles(zp_, zo, (k // AWQ_GROUP, n // 8))
        for j in range(8):
            q[:, j::8] = (words >> (4 * j)) & 0xF
            zq[:, j::8] = (zwords >> (4 * j)) & 0xF
        sm = mmap_np(sp, so, np.uint16, (k // AWQ_GROUP, n))
        s = f16_np(np.asarray(sm[:, n0:n1]))                      # [k/128, chunk]
        gix = np.arange(k) // AWQ_GROUP
        a = (q - zq[gix]) * s[gix]
        return np.ascontiguousarray(a.T), np.ascontiguousarray(s.T)  # [chunk, k], [chunk, k/128]


class Gguf:
    """Row-slice reader over a GGUF, reusing the vectorised Q4_K/Q6_K dequantisers."""

    def __init__(self, path):
        self.path = path
        _, info, end = read_header(path)
        self.info = info
        self.base = (end + 31) // 32 * 32

    def has(self, name):
        return name in self.info

    def rows(self, name, r0, r1):
        ne, dt, off = self.info[name]
        n_in = ne[0]
        if dt == GGUF_TYPE_Q4_AG128:
            per_row = Q4AG_BYTES * (n_in // Q4AG_BLOCK)
            with open(self.path, "rb") as f:
                f.seek(self.base + off + r0 * per_row)
                raw = f.read((r1 - r0) * per_row)
            b = np.frombuffer(raw, dtype=np.uint8).reshape(r1 - r0, n_in // Q4AG_BLOCK, Q4AG_BYTES)
            sc = (b[:, :, 64:66].copy().view(np.uint16).reshape(-1)
                  .view(np.float16).astype(np.float32).reshape(r1 - r0, -1))
            zp = b[:, :, 66].astype(np.float32)[:, :, None]
            q = np.empty((b.shape[0], b.shape[1], Q4AG_BLOCK), dtype=np.uint8)
            q[:, :, 0::2] = b[:, :, 0:64] & 0xF
            q[:, :, 1::2] = b[:, :, 0:64] >> 4
            a = ((q.astype(np.float32) - zp) * sc[:, :, None]).reshape(r1 - r0, n_in)
            return a, sc  # the per-group scale is the lattice spacing
        per_row = {GGUF_TYPE_F32: n_in * 4, GGUF_TYPE_F16: n_in * 2}.get(dt)
        if per_row is None:
            per_row = (Q4K_BYTES if dt == GGUF_TYPE_Q4_K else Q6K_BYTES) * (n_in // 256)
        with open(self.path, "rb") as f:
            f.seek(self.base + off + r0 * per_row)
            raw = f.read((r1 - r0) * per_row)
        if dt == GGUF_TYPE_F32:
            return np.frombuffer(raw, dtype=np.float32).reshape(r1 - r0, n_in).copy(), None
        if dt == GGUF_TYPE_F16:
            return f16_np(np.frombuffer(raw, dtype=np.uint16)).reshape(r1 - r0, n_in), None
        if dt == GGUF_TYPE_Q4_K:
            a = deq_q4k_np(raw, r1 - r0, n_in)
            # exact spacing per 32-element sub-block: d * scale_j, read back out of the block
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, Q4K_BYTES)
            d = f16_np(np.frombuffer(b[:, 0:2].tobytes(), dtype=np.uint16))[:, None]
            s = b[:, 4:16]
            sc = np.empty((b.shape[0], 8), np.float32)
            for j in range(8):
                if j < 4:
                    sc[:, j] = s[:, j] & 63
                else:
                    sc[:, j] = (s[:, j + 4] & 0xF) | ((s[:, j - 4] >> 6) << 4)
            return a, (d * sc).reshape(-1, n_in // 32)
        a = deq_q6k_np(raw, r1 - r0, n_in)
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, Q6K_BYTES)
        d = f16_np(np.frombuffer(b[:, 208:210].tobytes(), dtype=np.uint16))
        sc = b[:, 192:208].astype(np.int8).astype(np.float32)
        return a, np.abs(d[:, None] * sc).reshape(-1, n_in // 16)  # spacing is d*sc per code


# ------------------------------------------------------------------------------- statistics

class Accum:
    """Streaming statistics for one (side, row range). O(1) + O(k) + O(n); no [rows, k] survives."""

    def __init__(self, k, group, codes, keep=True, fit=False):
        self.k, self.group, self.codes, self.keep = k, group, codes, keep
        self.dot = self.aa = self.oo = self.sm = self.sa = 0.0
        self.n = 0
        self.cnum = np.zeros(k) if keep else None
        self.cden = np.zeros(k) if keep else None
        self.coo = np.zeros(k) if keep else None
        self.rdot = []
        self.rnum, self.rden = [], []
        self.err_sum = self.err_n = self.half = self.one = 0
        self.err_max = 0.0
        self.fit = fit
        self.fit_sum = self.fit_n = self.fit_half = 0
        self.fit_max = 0.0
        self.fit_dev_max = 0.0
        self.floor_sum = self.floor_n = self.floor_half = 0
        self.floor_max = 0.0

    def add(self, o, a, step=None):
        """`step` is the artifact's lattice spacing at group resolution [rows, k/group], or None to
        infer it from the block span (an approximation: it is only right when codes 0 and max are
        both used, which is why AWQ and Q4_K pass the real value instead).

        The lattice numbers are measured against the **raw** truth, always. That is what makes G1 of
        `Docs/custom-quant-plan.md` §4 mean what it says - `is dequant(artifact) a 4-bit rounding of
        the bf16 truth?` - and it is what makes them comparable to the `floor` control below, which
        encodes that same raw truth. Measuring after a per-input-channel fit instead (see `--fold-fit`)
        moves the truth off the grid by an amount proportional to the fit's own noise, so the verdict
        depends on how much data the accumulator has seen: on a source-native image, where there is no
        fold to undo, the fitted reading scored 97.34 % while the round-trip proof says every element
        is within half a step. The fit is a *diagnostic* for a release that really does carry a
        diagonal (AWQ), never the gate number."""
        oa = o * a
        self.dot += float(oa.sum())
        self.aa += float((a * a).sum())
        self.oo += float((o * o).sum())
        self.sm += float(o.sum())
        self.sa += float(a.sum())
        self.n += o.size
        g = self.group
        rows, k = o.shape
        if self.keep:
            self.cnum += oa.sum(axis=0)
            self.cden += (a * a).sum(axis=0)
            self.coo += (o * o).sum(axis=0)
        self.rdot.append(oa.sum(axis=1))
        self.rnum.append((o * o).sum(axis=1))
        self.rden.append((a * a).sum(axis=1))
        if k % g:
            return
        blk = a.reshape(rows, k // g, g)
        if step is None:
            step = (blk.max(axis=2) - blk.min(axis=2)) / (self.codes - 1)
        step = np.maximum(step.reshape(rows, k // g), 1e-30)
        o3 = o.reshape(rows, k // g, g)
        e = np.abs(o3 - blk) / step[:, :, None]
        self.err_sum += float(e.sum())
        self.err_n += e.size
        self.err_max = max(self.err_max, float(e.max()))
        self.half += int((e <= 0.5).sum())
        self.one += int((e <= 1.0).sum())
        if self.fit:
            # Fold-aware control: undo the best diagonal on the input axis, then re-ask. A release
            # that really is W*diag(alpha) passes here and fails above; a different checkpoint fails
            # both. The diagonal is a running estimate over the rows seen so far, so the first chunks
            # are measured against a partial fit - diagnostic only, and reported with its own name.
            if self.keep:
                kv = (self.cnum / np.maximum(self.cden, 1e-30)).reshape(1, k // g, g)
            else:
                kv = self.dot / max(self.aa, 1e-30)
            ef = np.abs(o3 * kv - blk) / step[:, :, None]
            self.fit_sum += float(ef.sum())
            self.fit_n += ef.size
            self.fit_half += int((ef <= 0.5).sum())
            self.fit_max = max(self.fit_max, float(ef.max()))
            self.fit_dev_max = max(self.fit_dev_max, float(np.abs(kv - 1.0).max()))
        # control: what a *correct* min-max 4-bit encoding of the truth scores on the same grid
        lo = o.reshape(rows, k // g, g).min(axis=2, keepdims=True)
        hi = o.reshape(rows, k // g, g).max(axis=2, keepdims=True)
        s = np.maximum((hi - lo) / (self.codes - 1), 1e-30)
        ef = np.abs(o.reshape(rows, k // g, g) - (lo + np.round((o.reshape(rows, k // g, g) - lo) / s) * s)) / s
        self.floor_sum += float(ef.sum())
        self.floor_n += ef.size
        self.floor_half += int((ef <= 0.5).sum())
        self.floor_max = max(self.floor_max, float(ef.max()))

    def finish(self):
        om, am = self.sm / self.n, self.sa / self.n
        cov = self.dot / self.n - om * am
        sd = np.sqrt(max(self.oo / self.n - om * om, 0)) * np.sqrt(max(self.aa / self.n - am * am, 0))
        rn, rd = np.concatenate(self.rnum), np.concatenate(self.rden)
        # Post-fit correlation, both axes, in closed form: with the optimal diagonal s (s = <o,a>/
        # <a,a> per column, or per row) the pooled correlation collapses to sqrt(S/<o,o>) where
        # S = sum(<o,a>^2/<a,a>). This is what an AWQ fold - a diagonal on either axis - cannot beat,
        # so a low number here rules out "same weights, folded" and not merely "same weights, scaled".
        rd_, rdt = np.concatenate(self.rden), np.concatenate(self.rdot)
        out_col = float(np.sum(self.cnum ** 2 / np.maximum(self.cden, 1e-30))) if self.keep else 0.0
        out_row = float(np.sum(rdt ** 2 / np.maximum(rd_, 1e-30)))
        oo_tot = float(np.sum(self.coo)) if self.keep else float(self.oo)
        kv = (self.cnum / np.maximum(self.cden, 1e-30)) if self.keep else None
        out = {
            "rms_o": np.sqrt(self.oo / self.n),
            "rms_a": np.sqrt(self.aa / self.n),
            "k_scalar": self.dot / self.aa if self.aa else 0.0,
            "corr": cov / max(sd, 1e-30),
            "rel_raw": np.sqrt(max(self.oo + self.aa - 2 * self.dot, 0.0) / max(self.oo, 1e-30)),
            "err_mean": self.err_sum / max(self.err_n, 1),
            "err_max": self.err_max,
            "half": self.half / max(self.err_n, 1),
            "one": self.one / max(self.err_n, 1),
            "fit_mean": self.fit_sum / max(self.fit_n, 1),
            "fit_max": self.fit_max,
            "fit_half": self.fit_half / max(self.fit_n, 1),
            "fit_dev_max": self.fit_dev_max,
            "floor_mean": self.floor_sum / max(self.floor_n, 1),
            "floor_half": self.floor_half / max(self.floor_n, 1),
            "row_rms": np.sqrt(rn) / np.maximum(np.sqrt(rd), 1e-30),
            "corr_col": np.sqrt(max(out_col, 0.0) / max(oo_tot, 1e-30)),
            "corr_row": np.sqrt(max(out_row, 0.0) / max(oo_tot, 1e-30)),
            "col": kv,
        }
        if kv is not None:
            out.update(col_med=float(np.median(kv)), col_p1=float(np.percentile(kv, 1)),
                       col_p99=float(np.percentile(kv, 99)),
                       col_logsd=float(np.std(np.log(np.maximum(kv, 1e-12)))))
        return out


def pearson(x, y):
    m = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if m.sum() < 16:
        return float("nan")
    lx, ly = np.log(x[m]), np.log(y[m])
    return float(np.corrcoef(lx, ly)[0, 1])


def slots(gguf):
    """gguf blk index -> checkpoint layer (awq-plan 4.1: blk n >= 52 is physical n - 24)."""
    out = {}
    for n in gguf.info:
        m = re.match(r"blk\.(\d+)\.", n)
        if m:
            b = int(m.group(1))
            out[b - 24 if b >= 52 else b] = b
    return out


# ------------------------------------------------------------------------------- the modes

# ------------------------------------------------------------------------------- the V-axis layout
#
# The reference converter rewrites the GDN value axis into "tiled" order (llama.cpp's
# `conversion/qwen.py::_reorder_v_heads`: reshape to [k_head, v_per_k, channel], then swap the two
# head axes), while the checkpoint stores it "grouped". Measured against the source, row for row, on
# the reference file: `in_proj_z` rows corr 0.9974 through this table vs 0.0677 with the identity,
# the value region of `in_proj_qkv` 0.9973 vs 0.0618, `out_proj`'s k axis 0.9973 vs 0.0561 - and
# `out_proj` is the role that made this section necessary, because its moved axis is the *input* one,
# so a naive row-for-row comparison scores 0.06 on a tensor that is stored correctly (`Docs/
# custom-quant-plan.md` §1.2). The bridge's tables are the same permutation (`hf::v_head_perm`), and
# their direction is gated by `out_proj_k_axis_is_reordered_through_the_permutation`.

LAYOUT = {"n_k": 16, "n_v": 32, "d_v": 128}


def read_layout(d):
    """The head layout, from the checkpoint's own config rather than from a constant."""
    import json
    try:
        with open(os.path.join(d, "config.json")) as f:
            tc = json.load(f).get("text_config", {})
    except OSError:
        return
    for key, name in (("linear_num_key_heads", "n_k"), ("linear_num_value_heads", "n_v"),
                      ("linear_value_head_dim", "d_v")):
        if key in tc:
            LAYOUT[name] = tc[key]


def v_head_perm(head):
    """`perm[destination] = source` over `n_v * head` entries: tiled reading grouped."""
    nk, nv = LAYOUT["n_k"], LAYOUT["n_v"]
    per = nv // nk
    p = np.zeros(nv * head, dtype=np.int64)
    for g in range(nk):
        for i in range(per):
            for dd in range(head):
                p[(i * nk + g) * head + dd] = (g * per + i) * head + dd
    return p


def source_vrows(role, path, off, n, k):
    """A part's source rows in the artifacts' order, or None when the identity does it.

    Gathered over the whole part at once (at most 8192 x 4096 f32 = 134 MB here), because a chunk of
    the tiled order pulls rows from anywhere inside the value region.
    """
    if role == "in_proj_qkv":
        v = n - LAYOUT["n_v"] * LAYOUT["d_v"]
        rows = np.concatenate([np.arange(v), v + v_head_perm(LAYOUT["d_v"])])
    elif role == "in_proj_z":
        rows = v_head_perm(LAYOUT["d_v"])[:n]
    elif role == "beta_alpha":
        rows = v_head_perm(1)[:n]
    else:
        return None
    return bf16_rows(path, off, k, 0, n)[rows]


# ------------------------------------------------------------------------------- the modes

def pair(orig, awq, gguf, sl, layer, role, side, chunk, keep=True, truth=None, fit=False):
    """Compare one role against the truth for one side; returns [stats per hf part].

    The truth is the bf16 source unless `truth = ("gguf", Gguf, slots)` names another GGUF - which is
    how two artifacts get judged by the same lattice test, and how the test runs its own null control:
    an image compared against itself must come back corr 1.0 and 100 % within half a step, or the
    instrument is lying (`Docs/awq-plan.md` §12F's [[control-before-comparison]] rule).

    Shapes, row counts and the role map always come from the source, whichever truth is in use: a
    comparison whose row offset was guessed proves nothing. Against the *source*, the source side is
    also re-ordered onto the artifacts' V-axis layout (`source_vrows`, and the k perm for `ssm_out`);
    against another GGUF both sides are already tiled, so nothing is reordered - and that asymmetry is
    why the pairing is stated here rather than in the accumulator.
    """
    tgguf, tsl = (None, None) if (truth is None or truth[0] != "gguf") else (truth[1], truth[2])
    suffix, parts = ROLES[role]
    # `ssm_out`'s value axis is its k axis: `v_head_perm(d_v)` is the element-level form of the group
    # permutation, exactly valid because a value head is one 128-block wide in this model.
    kperm = v_head_perm(LAYOUT["d_v"]) if (role == "ssm_out" and tgguf is None) else None
    res = []
    for mod, nrows, base in parts:
        p = f"{TRUNK}.{layer}.{mod}"
        if p + ".weight" not in orig:
            res.append(None)
            continue
        _, oshape, opath, ooff, _ = orig[p + ".weight"]
        n, k = oshape[0], (oshape[1] if len(oshape) > 1 else 1)
        rows = min(nrows, n)
        apath = awq.module(layer, mod) if side == "awq" else None
        gname = (f"blk.{sl[layer]}.{suffix}"
                 if (side == "gguf" and suffix and sl.get(layer) is not None) else None)
        tname = (f"blk.{tsl[layer]}.{suffix}"
                 if (tgguf is not None and suffix and tsl.get(layer) is not None) else None)
        if side == "awq" and apath is None:
            res.append(None)
            continue
        if side == "gguf" and (gname is None or not gguf.has(gname)):
            res.append(None)
            continue
        if tgguf is not None and (tname is None or not tgguf.has(tname)):
            res.append(None)
            continue
        if side == "gguf":
            dt = gguf.info[gname][1]
            grp, codes = {GGUF_TYPE_Q4_K: (32, 16), GGUF_TYPE_Q6_K: (16, 64)}.get(dt, (AWQ_GROUP, 16))
        else:
            grp, codes = AWQ_GROUP, 16
        gather = source_vrows(role, opath, ooff, n, k) if tgguf is None else None
        acc = Accum(k, grp, codes, keep=keep, fit=fit)
        for r0 in range(0, rows, chunk):
            r1 = min(r0 + chunk, rows)
            if tgguf is None:
                o = bf16_rows(opath, ooff, k, r0, r1) if gather is None else gather[r0:r1]
                if kperm is not None:
                    assert kperm.size == k, f"{role}: k perm covers {kperm.size}, not {k}"
                    o = o[:, kperm]
            else:
                o = tgguf.rows(tname, base + r0, base + r1)[0]
            if side == "awq":
                # Module-local: the AWQ release keeps each module's rows in the checkpoint's own
                # order, so only the gguf side needs the fusion base.
                a, st = awq.cols(apath, r0, r1)
            else:
                a, st = gguf.rows(gname, base + r0, base + r1)
            if o.shape != a.shape:
                raise SystemExit(f"{role} L{layer} {side}: truth {o.shape} vs candidate {a.shape} "
                                 "- the two files disagree about this tensor's shape")
            acc.add(o, a, st)
        res.append(acc.finish())
    return res


def mode_map(args, orig, awq, gguf, sl):
    """Which checkpoint layer is each gguf block - matched on tensors no quantiser touched.

    A_log and dt_bias are per-head f32 vectors that neither release quantises and whose layout is
    unambiguous in both files, which makes them a clean 64-float fingerprint. (conv1d is *not*:
    GGML stores it as [4, 8192] and the orientation is not knowable from the header, so a
    "match" there is luck.)
    """
    def gvec(name):
        return np.concatenate([gguf.rows(f"blk.{name}.ssm_a", 0, 1)[0].reshape(-1),
                               gguf.rows(f"blk.{name}.ssm_dt.bias", 0, 1)[0].reshape(-1)])

    inv = {}
    for L in range(40):
        a, b = (f"{TRUNK}.{L}.linear_attn.{x}" for x in ("A_log", "dt_bias"))
        if a in orig and b in orig:
            inv[L] = np.concatenate([hf_vec(orig, a), hf_vec(orig, b)])
    used = {}
    for b in sorted({int(re.match(r"blk\.(\d+)\.", n).group(1)) for n in gguf.info if n.startswith("blk.")}):
        if not gguf.has(f"blk.{b}.ssm_a"):
            continue
        g = gvec(b)
        score = sorted(((float(np.linalg.norm(iv - g) / np.linalg.norm(g)), L) for L, iv in inv.items()))
        used[b] = score[0][1]
        tag = b - 24 if b >= 52 else b
        dup = [x for x, L in used.items() if x != b and L == score[0][1]]
        print(f"blk.{b:<3} -> layer {score[0][1]:<3} (rel {score[0][0]:.2e})  next layer "
              f"{score[1][1]} (rel {score[1][0]:.2e})  [slot map says {tag}]"
              + (f"  ** duplicate of blk.{dup[0]} **" if dup else ""))


def mode_weights(args, orig, awq, gguf, sl):
    truth = None
    if args.ref_gguf:
        ref = Gguf(args.ref_gguf)
        truth = ("gguf", ref, slots(ref))
        print(f"truth = {os.path.basename(args.ref_gguf)} (not the source): the lattice test is applied "
              f"to the candidate against that file. Point it at the same file as --gguf for the null "
              f"control: corr 1.0 and 100 % within half a step, or the instrument is wrong.")
    if args.fold_fit:
        print("fold fit ON: the '<=0.5' column reads the truth after undoing a fitted per-input-channel "
              "diagonal (the AWQ fold). It is a diagnostic, and it is NOT the G1 number - G1 reads that "
              "column with the flag off.")
    print(f"{'L':>3} {'role':<12} {'side':<5} {'corr':>7} {'c|col':>7} {'c|row':>7} {'k_fit':>8} "
          f"{'col p1/p50/p99':>23} {'logsd':>6} | {'rel err':>8} {'err mean/max':>14} {'<=.5':>6} {'<=1':>6} "
          + (f"{'fit<=.5':>8} {'|dv|':>6} " if args.fold_fit else "")
          + f"| {'floor mean':>10} {'<=.5':>6}")
    for L in [int(x) for x in args.layers.split(",")]:
        for role in args.roles.split(","):
            for side in args.sides.split(","):
                for i, s in enumerate(pair(orig, awq, gguf, sl, L, role, side, args.chunk,
                                           truth=truth, fit=args.fold_fit)):
                    if s is None:
                        print(f"{L:>3} {role:<12} {side:<5} -- no tensor --")
                        continue
                    parts = ROLES[role][1]
                    tag = f"{role}:{parts[i][0].split('.')[-1]}" if len(parts) > 1 else role
                    fit = (f"{s['fit_half'] * 100:>7.1f}% {s['fit_dev_max']:>6.3f} "
                           if args.fold_fit else "")
                    # The per-channel fit vector is only worth its columns when they were kept; the
                    # lattice verdict columns are printed either way.
                    cols = (f"{s['col_p1']:>7.3f}/{s['col_med']:>7.3f}/{s['col_p99']:>7.3f} "
                            f"{s['col_logsd']:>6.3f}" if s["col"] is not None else " " * 30)
                    print(f"{L:>3} {tag:<12} {side:<5} {s['corr']:>7.4f} {s['corr_col']:>8.4f} "
                          f"{s['corr_row']:>8.4f} {s['k_scalar']:>8.4f} {cols} "
                          f"| {100.0 * s['rel_raw']:>7.3f}% {s['err_mean']:>6.3f}/{s['err_max']:>7.1f} "
                          f"{s['half'] * 100:>5.1f}% {s['one'] * 100:>5.1f}% {fit}"
                          f"| {s['floor_mean']:>10.3f} {s['floor_half'] * 100:>5.1f}%")


def mode_norms(args, orig, awq, gguf, sl):
    """The 1-D norms. gguf columns are candidate conventions; the smallest residual is the rule."""
    print(f"{'L':>3} {'norm':<22} {'rms(orig)':>10} | {'awq/orig':>9} {'sd/mean':>8} {'corr':>7} "
          f"| {'|g-o|':>9} {'|g-(o+1)|':>10} {'|g+o|':>9} {'|g-(1-o)|':>10}")
    for L in [int(x) for x in args.layers.split(",")]:
        for name, mod in NORMS.items():
            p = f"{TRUNK}.{L}.{mod}.weight"
            if p not in orig:
                continue
            o = hf_vec(orig, p)
            a = hf_vec(awq.idx, p)
            if not gguf.has(f"blk.{sl[L]}.{name}.weight"):
                continue
            g = gguf.rows(f"blk.{sl[L]}.{name}.weight", 0, 1)[0]
            r = a / np.where(np.abs(o) > 1e-12, o, np.nan)
            cand = [np.abs(g - o).mean(), np.abs(g - (o + 1)).mean(), np.abs(g + o).mean(),
                    np.abs(g - (1 - o)).mean()]
            print(f"{L:>3} {name:<22} {np.sqrt((o ** 2).mean()):>10.4f} | "
                  f"{np.nanmedian(r):>9.5f} {np.nanstd(r) / abs(np.nanmean(r)):>8.5f} "
                  f"{np.corrcoef(o, a)[0, 1]:>7.4f} | " + " ".join(f"{c:>9.5f}" for c in cand))


def mode_fold(args, orig, awq, gguf, sl):
    """alpha from the weights vs alpha from the norm that feeds them.

    AWQ replaces W by W*diag(alpha) and the norm in front by norm/alpha. `col` from `pair` is
    W_orig/W_awq = 1/alpha, and the norm ratio awq/orig is also 1/alpha, so an internally consistent
    release has both vectors equal: pearson(log) = +1 and median ratio = 1.00.
    """
    print(f"{'L':>3} {'norm -> projection':<40} {'alpha_w med(p1..p99)':>26} "
          f"{'alpha_n med':>12} {'r':>7} {'ratio':>7}")
    for L in [int(x) for x in args.layers.split(",")]:
        want = {"self_attn.q_proj": "attn_norm", "self_attn.k_proj": "attn_norm",
                "self_attn.v_proj": "attn_norm", "mlp.gate_proj": "post_attention_norm",
                "mlp.up_proj": "post_attention_norm", "linear_attn.in_proj_qkv": "attn_norm",
                "linear_attn.in_proj_z": "attn_norm"}
        for role, feed in (("q_proj", "attn_norm"), ("k_proj", "attn_norm"), ("v_proj", "attn_norm"),
                           ("o_proj", None), ("gate", "post_attention_norm"),
                           ("up", "post_attention_norm"), ("down", None),
                           ("in_proj_qkv", "attn_norm"), ("in_proj_z", "attn_norm"),
                           ("ssm_out", None)):
            r = pair(orig, awq, gguf, sl, L, role, "awq", args.chunk)[0]
            if r is None:
                continue
            mod = ROLES[role][1][0][0]
            an = None
            if feed:
                p = f"{TRUNK}.{L}.{NORMS[feed]}.weight"
                if p in orig and p in awq.idx:
                    o, a = hf_vec(orig, p), hf_vec(awq.idx, p)
                    an = o / a  # = alpha
            aw = 1.0 / np.maximum(r["col"], 1e-12)  # alpha from the weights
            rr = pearson(aw, an) if an is not None else float("nan")
            ratio = float(np.median(aw / an)) if an is not None and an.size == aw.size else float("nan")
            med = f"{np.median(aw):.3f}({np.percentile(aw, 1):.2f}..{np.percentile(aw, 99):.2f})"
            print(f"{L:>3} {feed + ' -> ' + mod if feed else '(no norm) -> ' + mod:<40} {med:>26} "
                  f"{(f'{np.median(an):.3f}' if an is not None else '-'):>12} {rr:>7.3f} {ratio:>7.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="/home/justin/Documents/AI/Models/SenseLoop/orig")
    ap.add_argument("--awq", default="/home/justin/Documents/AI/Models/SenseLoop/awq")
    ap.add_argument("--gguf",
                    default="/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf")
    ap.add_argument("--mode", default="weights", choices=["map", "weights", "norms", "fold"])
    ap.add_argument("--ref-gguf", default="",
                    help="use another GGUF as the truth instead of the bf16 source (G1 in "
                    "Docs/custom-quant-plan.md; identical to --gguf for the null control)")
    ap.add_argument("--fold-fit", action="store_true",
                    help="additionally measure the lattice error after undoing a fitted per-input-channel "
                    "diagonal, i.e. the reading that is fair to a release carrying an AWQ fold. Off by "
                    "default: G1 reads the raw-truth number (see Accum.add).")
    ap.add_argument("--roles", default="gate,up,down,q_proj,o_proj",
                    help="comma-separated role names from ROLES, or '*' for all of them")
    ap.add_argument("--sides", default="awq,gguf")
    ap.add_argument("--layers", default="0,3,20")
    ap.add_argument("--chunk", type=int, default=512)
    args = ap.parse_args()
    args.chunk -= args.chunk % 8
    if args.roles == "*":
        args.roles = ",".join(ROLES)
    read_layout(args.orig)
    orig = st_index(args.orig)
    awq = Awq(st_index(args.awq))
    gguf = Gguf(args.gguf)
    sl = slots(gguf)
    {"map": mode_map, "weights": mode_weights, "norms": mode_norms, "fold": mode_fold}[args.mode](
        args, orig, awq, gguf, sl)


if __name__ == "__main__":
    main()
