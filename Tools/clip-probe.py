#!/usr/bin/env python3
"""Tools/clip-probe.py — how much does step E1's objective actually buy on this checkpoint?

`q4ag_encode_clip` (`Engine/crates/sn-core/src/dq.rs`) minimises the per-block sum of squared errors.
Before spending GPU minutes on G3 for a clipped image, this answers the two host-side questions that
decide whether the search is even pointed at the right thing:

  1. how much squared error does the best clipped candidate remove from min-max, on real blocks?
  2. where does that optimum sit - inside a clip grid of `CLIP_MAX` of the span, or beyond it?
     (parametrising the clip as a fraction of the **span** is the natural first guess and the wrong
     one for an outlier-dominated block, because the outlier is what makes the span big; a
     **drop-count** grid - "how many elements may be worse so the rest get finer steps" - is
     scale-free, so both are measured here and the numbers decide.)

The encoder is re-implemented in numpy exactly as the Rust writes it - f16 scale, integer zero point,
the representability bump, round-to-nearest codes - because this is the encoder's own claim under
test, not the reader's. Cross-checked against the Rust by `sn convert quant`'s G0 line and by the
`q4_ag128` lattice reader in `Tools/orig-audit.py`.

usage: clip-probe.py [--orig DIR] [--layers 3,16] [--roles ffn_gate,attn_q,ffn_down,...]
                     [--rows-per-role 100] [--steps 6] [--clip-max 0.30] [--max-drop 16]
"""
import argparse
import os
import sys

import numpy as np

TRUNK = "model.language_model.layers"


def st_index(d):
    """name -> (dtype, shape, path, abs_offset, nbytes) over every shard (as `orig-audit.py`)."""
    import json
    import struct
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
    with open(path, "rb") as f:
        f.seek(base + r0 * k * 2)
        raw = f.read((r1 - r0) * k * 2)
    u = np.frombuffer(raw, dtype=np.uint16).reshape(r1 - r0, k)
    return (u.astype(np.uint32) << 16).view(np.float32)


def encode_span(src, lo, hi):
    """One candidate: the Rust `q4ag_encode_span` in numpy. src is [m, 128] f32.

    Returns per-block (sum of squared errors, worst |error|, scale). The step is an f16 and the
    representability bump increments its **bit pattern**, exactly as `f32_to_f16(scale) + 1` does in
    Rust - incrementing its value by 1.0 would be a different (much coarser) encoder."""
    sb = np.float16((hi - lo) / np.float32(15.0)).view(np.uint16).copy()
    scale = sb.view(np.float16).astype(np.float32)
    bad = (hi - np.minimum(lo, 0.0)) > 14.5 * scale
    guard = 0
    while bad.any() and guard < 4096:
        sb[bad] = (sb[bad].astype(np.uint32) + 1).astype(np.uint16)
        scale = sb.view(np.float16).astype(np.float32)
        bad = (hi - np.minimum(lo, 0.0)) > 14.5 * scale
        guard += 1
    scale = np.maximum(scale, 1e-30)
    zp = np.clip(np.round(-lo / scale), 0, 255)
    q = np.clip(np.round(src / scale[:, None]) + zp[:, None], 0, 15)
    got = (q - zp[:, None]) * scale[:, None]
    e = got - src
    return (e * e).sum(axis=1), np.abs(e).max(axis=1), scale


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="/home/justin/Documents/AI/Models/SenseLoop/orig")
    ap.add_argument("--layers", default="3,16")
    ap.add_argument("--roles", default="ffn_gate,attn_q,ffn_down,attn_qkv_gate,attn_v")
    ap.add_argument("--rows-per-role", type=int, default=100)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--clip-max", type=float, default=0.30)
    ap.add_argument("--max-drop", type=int, default=16)
    args = ap.parse_args()

    idx = st_index(args.orig)
    mods = {"ffn_gate": "mlp.gate_proj", "attn_q": "self_attn.q_proj",
            "ffn_down": "mlp.down_proj", "attn_qkv_gate": "linear_attn.in_proj_qkv",
            "attn_v": "self_attn.v_proj"}
    rng = np.random.default_rng(7)
    tot = dict(n=0, mm=0.0, span_best=0.0, drop_best=0.0, over=0, blocks=0)
    gains_span, gains_drop, drop_at, span_at = [], [], [], []
    per = {}
    for L in [int(x) for x in args.layers.split(",")]:
        for role in args.roles.split(","):
            p = f"{TRUNK}.{L}.{mods[role]}.weight"
            if p not in idx:
                continue
            _, shape, path, off, _ = idx[p]
            n, k = shape
            nb = k // 128
            rows = rng.integers(0, n, size=max(1, args.rows_per_role))
            blocks = []
            for r in rows:
                b = bf16_rows(path, off, k, int(r), int(r) + 1).reshape(1, nb, 128)
                blocks.append(b[0])
            blk = np.concatenate(blocks, axis=0).astype(np.float32)
            lo, hi = blk.min(axis=1), blk.max(axis=1)
            mmb, _, _ = encode_span(blk, lo, hi)
            # (a) a clip grid expressed as a fraction of the span
            best_span, best_span_c = np.full(len(blk), np.inf), np.zeros(len(blk))
            for ci in range(args.steps):
                cl = ci * args.clip_max / args.steps
                for cj in range(args.steps):
                    ch = cj * args.clip_max / args.steps
                    sse, _, _ = encode_span(blk, lo + cl * (hi - lo), hi - ch * (hi - lo))
                    upd = sse < best_span
                    best_span[upd], best_span_c[upd] = sse[upd], ci + cj
            # (b) a drop-count grid: scale-free, "at most j elements may be worse at either end"
            srt = np.sort(blk, axis=1)
            best_drop, best_drop_j = np.full(len(blk), np.inf), np.zeros(len(blk))
            for i in range(0, args.max_drop + 1, max(1, args.max_drop // (args.steps - 1))):
                for j in range(0, args.max_drop + 1, max(1, args.max_drop // (args.steps - 1))):
                    l2, h2 = srt[:, i], srt[:, -(j + 1)]
                    keep = h2 > l2
                    sse = np.full(len(blk), np.inf)
                    if keep.any():
                        sse[keep], _, _ = encode_span(blk[keep], l2[keep], h2[keep])
                    upd = sse < best_drop
                    best_drop[upd], best_drop_j[upd] = sse[upd], i + j
            tot["n"] += blk.size
            tot["mm"] += float(mmb.sum())
            tot["span_best"] += float(best_span.sum())
            tot["drop_best"] += float(best_drop.sum())
            tot["blocks"] += len(blk)
            tot["over"] += int((best_span_c >= 2 * (args.steps - 1)).sum())
            gains_span += list(1.0 - best_span / np.maximum(mmb, 1e-30))
            gains_drop += list(1.0 - best_drop / np.maximum(mmb, 1e-30))
            drop_at += list(best_drop_j)
            span_at += list(best_span_c)
            per[role] = (float(mmb.mean()), float(best_span.mean()), float(best_drop.mean()),
                         float(np.median(best_drop_j)))
            print(f"  L{L:<3} {role:<13} {len(blk):>6} blocks  min-max SSE/block {mmb.mean():.3e}"
                  f"  span-grid {best_span.mean():.3e}  drop-grid {best_drop.mean():.3e}")
    g_s, g_d = np.array(gains_span), np.array(gains_drop)
    print(f"\n{tot['blocks']} blocks / {tot['n']} elements from {args.orig}")
    print(f"  total squared error   min-max {tot['mm']:.4e}   span-grid best {tot['span_best']:.4e}"
          f"   drop-grid best {tot['drop_best']:.4e}")
    print(f"  squared-error removed  span-grid {100 * (1 - tot['span_best'] / tot['mm']):.2f} %"
          f"   drop-grid {100 * (1 - tot['drop_best'] / tot['mm']):.2f} %")
    for nm, g, at in (("span", g_s, span_at), ("drop", g_d, drop_at)):
        print(f"  per-block gain ({nm}-grid) median {100 * np.median(g):.2f} %  "
              f"p90 {100 * np.percentile(g, 90):.2f} %  blocks gaining > 20 %: "
              f"{100 * (g > 0.2).mean():.1f} %   optimum at the grid edge: "
              f"{100 * (np.array(at) >= max(np.max(at), 1) * 0.98).mean():.1f} %")
    print("\n  RMS weight error vs the source, per role (what G1's lattice columns cannot compare):")
    for role, (mm, bs, bd, dj) in per.items():
        print(f"    {role:<13} min-max {np.sqrt(mm / 128):.3e}  span-grid {np.sqrt(bs / 128):.3e}"
              f"  drop-grid {np.sqrt(bd / 128):.3e}  (median drop {dj:.0f})")


if __name__ == "__main__":
    main()
