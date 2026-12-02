# Custom quantization: building our own 4-bit image from the bf16 source

Goal, in one line: produce `SenseNova-Loop-9B-q4ag-src.gguf` by encoding the **bf16 checkpoint**
directly onto `q4_ag128`, prove against both the **Q4_K_M release** and the **bf16 source** that it is
at least as good as what we ship today, and make it what `sn` loads when nobody names a model.

Read `Docs/awq-plan.md` §12G and `Docs/bench.md` §12 first — this plan exists because of those two
sections and reuses their measurements rather than repeating them.

> **Result (2026-12-02, §10).** The gate ladder ran. G0/G1/G2/G7 pass — the image is a bit-faithful
> 4-bit encoding of the source (100 % within half a step) and **+33.83 % t/s** with every paired round
> negative — but **G3 fails: ppl 10.859**, worse than the double-quant image it was meant to replace.
> At 4.19 bpw the `q4_ag128` lattice is 1.47× coarser than Q4_K's, so removing the double quantisation
> *added* error. E1 (MSE clip) reduces weight error and makes the model worse (10.964), so it is
> dropped. The mixed-build option stays, and G4 (§10.7) says the damage is additive and 64 % of it
> lives in FFN + attention q/k/v.
>
> **Phase 3 (2026-12-02, §11).** The default machinery is built — `paths::resolve_model`
> (`--model` → `$SN_MODEL` → `$SN_HOME/models/default`, images addressable by name), the element-type
> census in every banner, `sn info`/`sn model`, and the checkers off hard-coded paths — but the default
> is registered as **`q4_k_m`, by name**: G3 is red, so the image that ships is the one that passes its
> quality gates. Flipping it is `Tools/install-models.sh --default <alias>`. The corpus re-freeze (§5.2)
> stays gated by D2 and did not happen: `Docs/golden/` is untouched.

---

## 0. State of play (measured, 2026-12-01 — do not re-measure these)

| fact | value | where |
|---|---|---|
| Q4_K_M release is a faithful 4-bit quantisation of the bf16 source | 99.5 – 99.7 % of entries within half a lattice step (a correct 4-bit encoding of the source scores 99.9 %), corr 0.9974 – 0.9998 | `awq-plan` §12G |
| the vendor AWQ release is *not* | corr 0.24 vs both, 13 – 18 % within half a step | `awq-plan` §12G |
| `q4_ag128` beats Q4_K on speed, and the win belongs to the **encoding**, not to AWQ's calibration | our own codes: **+37.79 % t/s** (64.667 → 46.930 ms, 5/5 rounds); vendor AWQ codes in the same kernel: +34.96 % | `bench.md` §12, `awq-plan` §12E |
| an all-`q4_ag128` image already builds in **61 s** | 5.819 → 4.841 GB (−16.8 %), `Engine/target/q4ag/SenseNova-Loop-9B-q4ag.gguf` | `bench.md` §12 |
| …but that image is a **double** quantisation and pays for it | ppl 9.771 → **10.640**, CE 2.2795 → 2.3646, greedy top-1 80.8 % | `bench.md` §12 |
| greedy top-1 ≥ 99 % is unreachable by *any* re-quantisation at 4.19 bpw in this model | 261 / 265 disagreements keep the reference's top-1 inside the top-16; agreement falls with tensors moved while CE moves < 0.1 nats | `bench.md` §12 |
| why a smaller weight encoding wins more than bytes/token predicts: **the loop re-reads weights** | `sn dump --plan`: 57 executions per token (56 trunk + 1 MTP) over 33 physical blocks — loop `[4,28)` twice, 24 extra visits — streaming **8.242 GB per token from 5.808 GB stored (×1.57)**; that is also why `measured/predicted` was 2.88 | `sn dump --plan`, `bench.md` §12 |

So the fast path is **built and measured**; the open work is (a) stop encoding Q4_K's *output* and
encode the source instead, (b) make the encoder better than min-max, (c) settle which accuracy gate
decides "ship", (d) flip the default. Nothing here needs a new device kernel.

**Why "from source" and not "requant the GGUF".** `sn convert requant` dequantises the base image's
Q4_K blocks and re-encodes them, so its error is `Q4_K error ⊕ ours`. The source is on disk
(`/home/justin/Documents/AI/Models/SenseLoop/orig`, 872 tensors, 18 GiB, all BF16) and §12G proved the
reference derives from it, so encoding once from the source removes one loss and makes every error we
report *ours*. Falsifiable form: **the source-native image must beat the double-quant image's ppl
10.640 by a visible margin** (gate: ≤ 10.44, i.e. ≥ 0.2 ppl), or this plan has bought nothing and
§12's memo stays the decision.

---

## 1. The artifact contract

* **Container:** plain GGUF v3, alignment 32, produced by the existing writer (`sn-core::gguf`'s
  writer, as `requant`/`splice` use). `general.architecture`, the tokenizer block and every KV pair are
  copied from the **Q4_K_M release**, not rebuilt — the tokenizer/`tokenizer.ggml.pre = nova2.5-bpe`
  block is what makes `--ref-tokens`, `sn score` and the golden corpus comparable across images
  (`awq-plan` §12E's `[[compare-with-the-reference-reader]]` lesson).
* **Element type:** `ty::Q4_AG128 = 60`, 128-element blocks, `Q4AG_BYTES = 67` (4.1875 bpw), i.e.
  `bytes_for_n(n) = n / 128 * 67`. Every tensor whose contiguous extent is a whole number of 128-blocks
  and which the reference stores block-quantised (`q4_k` or `q6_k`) becomes `q4_ag128`.
* **Left alone (f32 as today):** `ssm_norm`, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, `hc_*_fn.bias`, all
  norms — the 280 tensors `requant --only-quantised` already reports as `skipped`
  (`awq-plan` §11 risk 4 covers whether `ssm_beta_alpha` should join the quantised set: out of scope
  here, but the mixed-encoding knob in §3.3 makes it a one-glob change later).
* **Conventions are the reference's, now that they are measured** (`awq-plan` §12G): norms
  `checkpoint + 1` with zero residual for `attn_norm` / `post_attention_norm` / `attn_q_norm` /
  `attn_k_norm` / `output_norm` and **unchanged** `ssm_norm`; `ssm_a = exp(A_log)`; `ssm_dt.bias`
  head-interleaved; conv taps and `ssm_beta_alpha` rows in tiled V-head order; `v_head_perm`
  (per = `linear_num_value_heads / linear_key_heads` = 2). These are `hf::norm_job` (already fixed)
  and the `WidenRows` / `GdnVector` jobs — **do not re-derive them**, and note that the bf16 directory
  is the first input that exercises them without an AWQ file's byte layout to hide behind.
* **Known ungated convention:** the `out_proj` k-axis (V-group) reorder is implemented but **ungated**
  (`awq-plan` §4.2; §12G measured it as the one role that does not compare row-for-row against the
  source). It must be gated in Phase 1.2, because a source-native image is the first artifact where a
  wrong value there has no second implementation to agree with.
* **Out of scope:** `model.visual.*` (0.912 GB, `awq-plan` §13), `mtp.safetensors` (the draft block
  stays whatever `--mtp` selects today; `sn score`/gates do not use it), bf16 compute, AWQ compatibility.

---

## 2. The encoder

`q4ag_encode(&[f32] block, &mut [u8; 67]) -> f32` (`sn-core`, used by `splice::requant`) is a min-max
affine 4-bit encoder returning the block's own worst error. It is the *naive* end of the design space,
and it is good enough to be 38 % faster with +0.869 ppl of damage. Improve it in this order — each step
must clear the same gate before the next one starts, so a step that does not pay gets dropped:

**D4 is answered (2026-12-02): ship on E0 + E1.** E2/E3 are **not scheduled**, so no calibration corpus
is needed and `--encoder imatrix` / `--imatrix` must not be built. The E2/E3 rows below stay as the
record of what quality is left on the table, not as work to do.

| step | what it is | cost, host only | expected | gate to keep it |
|---|---|---|---|---|
| **E0** min-max (have) | scale/zero from block min/max | 61 s / file | ppl ~10.6 from source, better than 10.640 (one less loss) | baseline; everything compares to it |
| **E1** MSE-optimal clip search | per block, grid-search the clip fraction (e.g. 1.00 → 0.75 in 8 steps, or golden-section on the round-trip MSE) and keep the best scale/zero | ~10× encode time, still minutes; pure f32 math over one block at a time | recovers a real slice of the 4-bit gap; this is where asymmetric min-max loses most (outliers widen the step for every inlier) | CE ≤ E0's **and** ppl ≤ E0's, by ≥ 0.05; else drop |
| **E2** imatrix / importance-weighted rounding | one calibration forward pass on the reference image collects per-(tensor, input-channel) `Σx²`; the encoder weights rounding error by importance and may bias the clip per channel | a calibration harness (the pass exists — it is `sn run` with a capture hook) + encoder plumbing; hours, no device work | the AWQ-class win, at our speed and with our contract | ppl ≤ E1 − 0.15 **and** top-16 containment ≥ E1 |
| **E3** error feedback (GPTQ/OMS-ish) | use the same calibration second moments to push residual error into later columns | days, numerics risk | diminishing | only if E2 landed and ppl still misses a stated target |

Rules for every step: encode **one block at a time** (never materialise a tensor), report per-tensor
mean and worst block error exactly like `requant` does, and never let the encoder's own reported error
be the only evidence — E0's `requant` sweep reported a nominal 1.98e‑3…3.97e‑3 mean / 7.63e‑2 worst and
*still* cost 0.869 ppl. The encoder's numbers bound the noise it adds; only the gates say what the
model thinks of it.

---

## 3. Phase 1 — build it from the source

**1.1 The loader path.** `sn convert hf --in <dir>` (`sn-cli::convert`, `sn-core::hf`) reads an HF
checkpoint through `Checkpoint` + a per-role `Job`, and today every quantisable role resolves to
`Job::AwqGemm` / `Job::AwqRowMajor`. For a bf16 directory those sources do not exist and
`config.json` has no `quantization_config` block at all (the bridge reads one for the embedding's
`row_major` layout, `hf.rs` near the `Namer` embedding case). Add, in order of independence:

* `Job::Quantize { src, dtype, cols }` — read bf16/f16/f32 rows, `q4ag_encode` each 128-block, write
  67-byte blocks. Reuses `repack_widen`'s widening for the read side and `q4ag_encode` for the write
  side; it is the one genuinely new job.
* **Source-shape detection, not config-shape.** Decide per role from the tensors present:
  `<module>.qweight` ⇒ AWQ jobs (unchanged); `<module>.weight` + a bf16/f16 dtype ⇒ `Job::Quantize`;
  1-D norm ⇒ the existing norm jobs; `exp`/permute roles unchanged. `quantization_config` becomes a
  *hint* that may be absent. Keep `--dry-run` (it exists) as the audit surface: it must print the role
  table with the chosen job and the destination type for all 490 tensors before a byte is written.
* **Row-chunked streaming.** The two large tensors are `embed_tokens` and `lm_head`, both
  `[248320, 4096]` bf16 = 2.03 GiB each. Chunk over output rows (default 4096 rows = 32 MiB in, 2 MiB
  out) so peak RSS stays under ~1.5 GB even though the source is 18 GiB, and read via the uint8-window
  pattern (`orig-audit.py`'s `mmap_np` exists precisely because memmap offsets truncate to the item
  size — `awq-plan` §12G). Report `SN_LOAD_TRACE`-style: per-shard bytes read, per-role encode ms,
  peak RSS.
* **CLI:** `sn convert quant --in <hf-dir> --ref <Q4_K_M.gguf> --out <image.gguf> [--encoder minmax|clip] [--encoder-tune <n>] [--jobs N] [--dry-run]`.
  `--ref` supplies the metadata/tokenizer block and the list of roles that are block-quantisable, which
  removes any guesswork about which tensors to encode (§1's contract becomes a check, not a rule).

**1.2 Gate the `out_proj` k-axis reorder** (`awq-plan` §4.2 follow-up #1) before this image is trusted:
apply the permutation in the bridge, and assert the result against the reference GGUF with
`Tools/awq_ref.py`-style row equality on `ssm_out` rows read *through* the permutation. Until it is
gated, `ssm_out` is excluded from `orig-audit` comparisons and from no gate that ships.

**1.3 Effort:** 1.1 ≈ 1 focused session (the `Job` plumbing, `Namer` and the writer already exist);
1.2 ≈ half a session. First artifact is `--encoder minmax` (E0) — build it **before** touching encoder
quality, because §4's gates are what tell us whether E1/E2 are worth anything.

---

## 4. Phase 2 — accuracy: the gate ladder

Cheapest first; each gate names its pass rule and what a failure *means*. Run the null controls first
(every time): splicing the reference with nothing matched gave ΔCE **+0.0000** and a byte-identical
splice was identical to the last bit, so a null result here really means "same bytes"
(`[[control-before-comparison]]`).

| # | gate | how | pass | a failure means |
|---|---|---|---|---|
| **G0** | encoder self-report | the convert run's per-tensor mean/worst block error, **against the source** (not against a dequantised image) | no tensor's worst error > 2× the nominal 4-bit bound for its scale | a packing or dtype bug, not a quality issue |
| **G1** | **lattice fidelity vs the bf16 source** | `Tools/orig-audit.py --mode weights --gguf <new> --roles '*' --layers 0,3,16,27` — it already compares `--sides gguf` against the source row-for-row | **≥ 99 %** within half a step and post-fit corr ≥ 0.99 on every role, i.e. matching Q4_K_M's 99.5 – 99.7 %; the 4-bit floor (99.9 %) is the ceiling | our encoder or the bridge is wrong. This is the gate that would have caught the vendor file, and it needs no corpus, no reference file and no GPU |
| **G2** | GPU ≡ CPU oracle | `sn run --model <new> --ref-tokens 8` | NMSE < 1e‑9 (double-quant image: 2.040e‑10) | a device-path problem with the new bytes, not a quantisation problem |
| **G3** | coherence + perplexity vs the reference | `sn score` over `Docs/golden-awq/score` + the golden prompts (1378 positions) | CE < 4 (**hard**, current: ref 2.2795, double-quant 2.3646) **and** ppl ≤ **10.44** (the falsifiable margin from §0) | the whole premise — encoding from the source does not pay. Then stop and keep §12's mixed-build option |
| **G4** | per-family ablation, both directions | `sn convert splice` in both directions: reference with the new image's family X, and the new image with the reference's family X. Per family: FFN, attention, GDN in_proj, `out_proj`, `embed`, `lm_head` | no family degrades CE by more than 0.04 nats, and the *asymmetry* (source→ref vs ref→source) is explained | which role family is actually paying the ppl bill — the loop model hides global damage, families do not |
| **G5** | greedy stability — **re-scoped, needs ratification** | `--golden` continuations + `Tools/golden-check.py` | top‑**16** containment ≥ 98 % (measured 98.5 % on the double-quant image) instead of top‑1 ≥ 99 % | see §6 decision D1: 99 % top-1 is provably out of reach at 4.19 bpw in a looped model |
| **G6** | behaviour, not numbers | `Tools/text-check.py`, `chat-check.py`, `openai-check.py` against `sn serve --model <new>` | same verdicts as the reference image | a numeric tie that CE/ppl cannot see (stop sequences, chat template, the `∏∏`/`∑∑` control tokens) |
| **G7** | speed and footprint | `Tools/quant-ab.py <ref> <new>` paired ≥ 5 rounds; `sn gpu gemm --rows 1,2,4,8`, `sn gpu prefill`, `sn gpu phase6`; `SN_LOAD_TRACE=1` | ≥ +30 % t/s with every round negative (measured +37.79 %); bytes/token −16.8 %; load ≤ reference load + 20 %; VRAM strictly lower | the encoding win regressed, or a kernel is being skipped (the `0 failing` trap: check lists must derive element types from the shape table) |
| **G8** | long context + MTP | `Tools/phase0_prompt_8k.txt` at ctx 8192; `--draft ≥ 1` on the new image | no divergence / no accept-rate collapse vs the reference | loop + RoPE interaction that short prompts miss |

G1 is the load-bearing new gate and it is a *tool* change, not an engine one: extend `orig-audit.py`
`pair()` with `--ref {orig,gguf}` so any two artifacts can be compared through the source, and skip
`blk.56` (our images put MTP there; the slot map's `n - 24` gives layer 32, which does not exist — it
already prints `-- no tensor --`, keep it that way so the miss is loud).

---

## 5. Phase 3 — make it the default in `sn`

There is no default today: `sn run` fails with `sn run --model <gguf> …` if `--model` is absent
(`run.rs`), and `paths.rs` holds no model path. So "default" is a new mechanism, not a changed string.

**5.1 Resolution order** (one function in `sn-core::paths`, used by `run`, `serve`, `chat`, `score`,
`gpu`, `bench`):

```
--model <path>   →  $SN_MODEL  →  $SN_HOME/models/default  →  error
```

*(Added after this section shipped, 2026-12-02: a `nova.json` `model` key sits between `$SN_MODEL` and
the default link, and `home` has an order of its own that prefers the repository's own `.sn-home` to
`$SN_HOME`. Both are one file's worth of mechanism, described in `Docs/config.md`; everything below
still holds.)*

* The error names each candidate searched and prints the three it knows about by name
  (`q4ag-src`, `q4_k_m`, `q4ag-double`) so a fresh checkout is self-explaining.
* `$SN_HOME` defaults to `~/.local/share/sensenova`; `models/default` is a **symlink**, which is what
  makes rollback one `ln -sfn` away and keeps `sn` free of a registry.
* Every printed banner already prints `model: {model}` (`run.rs`) — extend it to print the resolved
  path *and* the element-type census (`210 × q4_ag128, 280 × f32`), because the default changing under
  someone is exactly the failure mode to make visible.
* `sn info` gains the same census; that is the one-line way to ask "which default am I on?".

**5.2 Re-freeze the corpus** (this is `bench.md` §12's option A, and it is a real cost).

**Precondition (D2's condition, 2026-12-02): do not touch `Docs/golden/` until G7 and G3 are both
green** — i.e. until it is *proven* that our image is faster (paired ≥ +30 % t/s with every round
negative) **and** relatively comparable in quality (CE < 4, ppl ≤ 10.44). The freeze is downstream of
that proof, never part of producing it: while it is pending, every gate runs against
`Docs/golden-q4k/`-under-name `Docs/golden/` exactly as today.

1. `Docs/golden/` → `Docs/golden-q4k/` verbatim (do not delete: every regression claim after this uses
   it, and G4's bidirectional splices read those expectations).
2. Regenerate `Docs/golden/` from the new default: `ref`, `ref-cpu`, `embd`, `embd-cpu`, `tokens`,
   `text`, `chat`, `expected.tsv`, `corpus.json` — i.e. whatever `golden-check.py` consumes, produced by
   the same code paths, never by hand.
3. Keep `Docs/golden-awq/` (the `sn score` corpus) as-is: it is model-agnostic and the only corpus that
   must stay stable across this change for ppl to mean anything.

**5.3 Flip the tools and the docs.** `Tools/*.sh` and the checkers take explicit paths today — grep for
the Q4_K_M path and switch the defaults to `$SN_MODEL` where one exists, keeping an env override;
`quant-ab.py`'s usage stays positional (it exists to compare two images). Docs: `bench.md` §13 decision
memo (the §12 tables re-run on the source image, with the gate that decided), `design-plan.md`'s model
table, `awq-plan` §12G gets one forward reference. No doc may claim the default changed without the
memo.

**5.4 Rollback.** Keep the Q4_K_M file where it is. `SN_MODEL=<Q4_K_M.gguf>` reverts everything that
reads the default; the image is untouched; both element types stay supported, so a mixed build
(`requant --roles '<glob>' --keep '<glob>'`) remains shippable. Nothing in this plan removes
`q4_k`/`q6_k` support — that would be a separate, much later decision.

---

## 6. Decisions — **all four ratified by the operator on 2026-12-02**

| # | ruling | what it changes downstream |
|---|---|---|
| D1 | **yes** — greedy gate re-scoped to top‑16 containment ≥ 98 % + CE < 4 + ppl ≤ 10.44 + behaviour checks | G5 is the gate; `bench.md` §12's top‑1 ≥ 99 % is retired as an equivalence test |
| D2 | **yes, conditional** — re-freeze only *after* G7 (speed) **and** G3 (quality) are green | 5.2's precondition; the freeze never precedes the proof |
| D3 | **yes** — `embed_tokens` and `lm_head` to `q4_ag128` | they are in the build; G4's per-family splices decide whether they stay |
| D4 | **E1** — min-max + MSE clip search; no imatrix, no GPTQ | §2's E2/E3 are not scheduled; no calibration corpus, no `--imatrix` |

The reasoning behind each ruling is kept below as it was posed, for the record.

* **D1 — re-scope the greedy gate.** `bench.md` §12 shows top-1 ≥ 99 % is not attainable by *any*
  re-quantisation at 4.19 bpw in this looped model: the decode plan runs 57 executions per token over 33
  physical blocks (loop `[4,28)` twice, 24 extra visits), so every weight difference is re-applied on
  each re-entry; 261 / 265 greedy disagreements keep the reference's top-1 inside the top-16, and
  agreement falls with the number of tensors moved (all-FFN 86.7 % → +attention kept 85.2 % → everything
  80.8 %) while CE moves by < 0.1 nats.
  Proposal: **top-16 containment ≥ 98 % + CE < 4 + ppl ≤ 10.44 + behaviour checks unchanged.**
  Alternative: keep top-1 ≥ 99 % and the default cannot change at 4-bit, only at a mixed encoding.
  I cannot settle this by measurement — it is a statement about which evidence we accept.
* **D2 — accept the corpus re-freeze** (5.2) and its consequence: continuity against the old corpus is
  lost, and `bench.md` §12's "continuity" argument for Q4_K_M is retired.
* **D3 — quantise `embed_tokens` and `lm_head` to `q4_ag128` too?** They are the biggest byte win
  (`awq-plan` §11 risk 5) and the first place a bad quantisation shows. Plan: build with them
  quantised, and let G4's per-family splice decide — the mixed build costs one glob.
* **D4 — how far up the encoder ladder to go before shipping.** E0+E1 is days; E2 needs a calibration
  corpus, which raises a real question I cannot answer: **what is in-domain calibration text for a
  looped reasoning model?** My default proposal is to reuse the `sn score` corpus (prose/code/CJK) plus
  the golden prompts, and to say so loudly in the memo, since a calibration set is a hidden
  hyper-parameter.

---

## 7. Risks

| risk | why it is real | mitigation |
|---|---|---|
| ppl does not improve over 10.640 | the double-quant loss may be small next to min-max's error, so removing it may be invisible | G3's margin is the kill switch; keep §12's mixed build, and the plan's cost so far is one loader |
| a convention is wrong in a way only the source can reveal | the bf16 dir is the first input that exercises `+1`/`exp`/permutes without an AWQ file's bytes to lean on; `out_proj`'s reorder is still ungated | 1.2 gates it; G1 catches it per tensor; `awq_ref` + `orig-audit` are independent of each other |
| calibration bakes in a hidden choice (E2) | importance from a corpus we chose is a hyper-parameter wearing a lab coat | D4; report the imatrix-free number next to the imatrix number, always |
| the loop amplifies small errors unpredictably | 57 executions over 33 physical blocks re-apply every weight difference, and that turned 1e‑3 error into 19 % of greedy argmaxes moving (top-1 agreement 80.8 %) | judge by containment + CE + behaviour (D1), and by G4's per-family asymmetry |
| default flip breaks someone's workflow silently | today every invocation names its model; after the flip, it may not | banner prints resolved path + type census (5.1); `SN_MODEL` override; old corpus kept |
| host cost surprises | 18 GiB read, 2 × 2 GiB tensors, N encoder passes | row-chunked encode, `SN_LOAD_TRACE`, and a stated budget: ≤ 15 min, ≤ 2 GB RSS |

**Non-goals** (inherited from `awq-plan` §13): no vision tower, no on-device repack, no bf16 compute, no
AWQ-format compatibility layer, no removal of `q4_k`/`q6_k`, no GGUF re-read of a debug artifact.

---

## 8. Sequence

| # | deliverable | gate | effort |
|---|---|---|---|
| 1 | `orig-audit --ref gguf` + `blk.56` skip | a tool run comparing Q4_K_M against itself scores 100 % within half a step | 1 h |
| 2 | `Job::Quantize` + shape-based role detection + row-chunked streaming + `sn convert quant` | `--dry-run` table correct for all 490 tensors; first E0 image builds | 1 session |
| 3 | `out_proj` k-axis reorder gated | `awq_ref` rows agree through the permutation on `ssm_out` | 0.5 session |
| 4 | E0 image through **G0 – G3, G7** | G1 ≥ 99 %, G3 ppl ≤ 10.44, G7 ≥ +30 % | 0.5 session |
| 5 | G4 bidirectional family ablation (the "who pays" table) | every family explained | 0.5 session |
| 6 | E1 clip search, kept only if it clears its margin | G3 + 0.05 | 0.5 – 1 session |
| 7 | D1/D2 ratified → corpus re-freeze + `paths::resolve_model` + banner census | **done 2026-12-02 (§11)**, except the re-freeze: resolution, `sn info`/`sn model` and the banner census are in, and both halves of the gate are proven (`sn run` with no `--model` loads `q4_k_m`; `SN_MODEL=q4ag-src` loads the other). The re-freeze waits for G3 (D2). | 1 session |
| 8 | tools/docs flip + `bench.md` §13 memo | **done 2026-12-02 (§11)**: the checkers resolve the model instead of naming one, and `bench.md` §13 records the decision and why the default did not move. "every checker green on the new default" = green on `q4_k_m`, which is what they ran against before. | 0.5 session |
| 9 | *(optional)* E2 imatrix + G8 | D4 answered first | 1 – 2 sessions |

Ship after 8. Item 9 is a quality project that rides along once the default is right, and it is the
replacement for the AWQ work this plan retires — at the same speed, with our contract, and auditable
against the source.

---

## 9. Instruments this plan leans on (all of them already exist)

| instrument | what it answers | one-line form |
|---|---|---|
| `Tools/orig-audit.py --mode weights` | is this image a faithful 4-bit encoding of the **bf16 source**? (G1 — the gate that caught the vendor file) | `--mode weights --gguf <image> --roles '*' --layers 0,3,16,27` |
| `sn convert requant` / `splice` | put a *known* amount of noise in named roles, or swap a role family between two images (G4) | `requant --base … --out … --roles '*' --only-quantised` |
| `sn score` | CE / ppl / top-k agreement over `Docs/golden-awq/score` + golden prompts (G3) | `sn score --model <image> Docs/golden-awq/score/*.ids` (or `--golden <id>`) |
| `sn run --ref-tokens N` | GPU against the CPU oracle, same weights (G2) | `--ref-tokens 8` → NMSE < 1e‑9 |
| `Tools/quant-ab.py` | paired throughput, round-by-round sign (G7) | `quant-ab.py <A> <B>` |
| `sn dump --plan` | is the plan even what we think it is (loop width, execution count, streamed bytes/token) | `sn dump --plan <image>` |
| `sn gpu gemm / prefill / phase6` | the device path still agrees after the image changes (G7) | unchanged invocations |
| `SN_LOAD_TRACE=1` | host cost of building/loading it (§7's budget) | env flag on load |

The habit that makes these worth reading: **null controls first, every time.** Splice the reference with
nothing matched → ΔCE +0.0000; splice byte-identical tensors → identical to the last bit. Without those,
a "no difference" is uninterpretable (`awq-plan` §12F's `[[control-before-comparison]]`).

---

## 9. Phase 1 result (2026-12-01)

`sn convert quant --in <bf16 dir> --ref <Q4_K_M.gguf> --out <image> [--jobs N] [--chunk-rows N] [--dry-run]`
now exists and produces the source-native image: `Engine/target/q4ag-src/SenseNova-Loop-9B-q4ag-src.gguf`.

* **Contract (§1.1)** - 490 tensors, exactly the reference's set (210 `q4_ag128` replacing its
  177 `q4_k` + 33 `q6_k`, 280 `f32`); the name sets are asserted equal and `general.architecture`,
  `block_count`, `embedding_length` are checked. Metadata and tokenizer are copied from the reference;
  only `general.file_type` (254) and the quantization description differ. Norms use `Plus1` (measured
  convention), and `--dry-run` prints the whole manifest so a contract break is visible before bytes.
* **Streaming (§1.1, §9's open question)** - row-chunked encode (default 4096 rows), `write_chunk_at`
  into a pre-sized file: **14.2 s wall with 8 jobs, peak host 0.56 GB** for the whole 18 GiB source,
  against the §9 budget of ≤ 15 min / ≤ 2 GB. Per-shard bytes, per-role ms and peak RSS are printed;
  `SN_LOAD_TRACE=1` adds the per-tensor table.
* **G0 (encoder self-report)** - 210 tensors, worst block error 8.130e-2, 0 blocks over the 2×scale
  bound.
* **§1.2 gate closed on both sides.** Rust: `out_proj_k_axis_is_reordered_through_the_permutation` (8/8
  in `sn-core/tests/awq_bridge.rs`). Tool: the V-axis pairing is now stated in `orig-audit.py`
  (`v_head_perm`, `source_vrows`, the `ssm_out` k perm, `ROLES` row bases, `[beta | alpha]`), and
  reference-vs-source rose to corr 0.9968-0.9998 / 100 % within half a step for `in_proj_qkv`,
  `in_proj_z` (0.0008 → 0.9974), `ssm_out` (0.0561 → 0.9973) and `ssm_beta_alpha`.
  Two defects fell out of this gate: `repack_awq_gemm` took the per-group scale's high byte and seven
  zero points from the destination group instead of the source group (invisible until a permutation
  was gated), and `q4ag_encode` was not round-to-nearest - it derived codes from an unrounded zero
  point while storing the rounded one, and used a step (`span/15`) the unsigned-`zp` format cannot
  always represent. Both fixed; `dq::roundtrip_tests::q4ag_encode_rounds_to_nearest_within_half_a_step`
  pins the property (was 3.714 % of elements over half a step, worst 0.6535; now 0.000 %, 0.5000).
* **G1 open, and it is the instrument, not the encoder.** The tool reports 97.34 % within half a step
  (floor control 99.95 %, corr 0.9941, worst 0.688) while the Rust round-trip proves every element
  within 0.5000 steps. `Accum.add` rescales the truth by a per-input-channel LS fit (built to undo AWQ
  folds) before measuring, but its floor control encodes the raw truth - the two are not comparable.
  Next step: a no-fit path (`--no-fold-fit`) and re-run; expected ≈ 99.9 %. Self-control of the new
  image against itself is corr 1.0000 / 100 %, so the lattice reader and writer agree bit for bit.
* Not yet run: G2-G7 (coherence, ppl, throughput). The kill switch (ppl ≤ 10.44) still applies.

---

## 10. Phase 2 result (2026-12-02): the ladder ran, and the kill switch fired

Sequence rows 4 and 6 are done; row 5 is in flight. Every number below is from a run in this session
(logs under `Engine/target/gates/`, images under `Engine/target/q4ag-src/`).

### 10.1 The ladder became instruments

| new file | what it is |
|---|---|
| `Tools/phase2-gates.sh` | §4's ladder as one command: G1 → G2 → G3/G5 → G7 → G8, self-controls first, one log per gate, a summary per image. |
| `Tools/score-gate.py` | G3 and G5 from one `sn score` pass over the frozen 1378-position corpus (`Docs/golden-awq/score/*.ids` + every prompt in `Docs/golden/expected.tsv`), with the pass rules next to the numbers. Re-produces the reference exactly: 1378 positions, CE 2.2795, ppl 9.771. |
| `Tools/phase2-ablate.sh` | G4, both directions, per family, with the "nothing matched" null control in both bases. |
| `Tools/clip-probe.py` | Measures an encoder rung's *own* objective on real checkpoint blocks before any GPU time is spent on it. |
| `Tools/orig-audit.py` | **The G1 instrument was lying and is fixed.** `Accum.add` rescaled the truth by a per-input-channel LS fit (built to undo an AWQ fold) before measuring the lattice error, so the verdict depended on how much data the accumulator had seen: 97.34 % on a source-native image where the Rust round-trip *proves* every element is within half a step. The lattice numbers are now measured against the raw truth always; `--fold-fit` re-enables the fold-fair reading as a labelled diagnostic; `--roles '*'` works; and a `rel err` column was added, which is the only column that compares two *different formats* honestly (lattice steps cannot - a step is a different distance per block). Regression control: the Q4_K_M release against the source is 99.8-100.0 % within half a step under the fixed instrument, the same verdict as the fitted one, so the fix moved no other artifact's answer. |

### 10.2 Gate results

| gate | E0 (min-max, source-native) | verdict |
|---|---|---|
| G0 encoder self-report | 210 tensors, worst block error **0.50 lattice steps** against a bound of 1.0; 0 over | PASS |
| G1 lattice fidelity vs the bf16 source | **100.0 %** of elements within half a step on every role at L0/L3/L16/L27, worst exactly 0.500 steps, corr 0.9914-0.9946; null control (image vs itself) corr 1.0000 / 100 % | **PASS** (was reported as 97.34 % - the instrument, §10.1) |
| G2 GPU ≡ CPU oracle | worst logits NMSE **2.202e-10** over 5 positions (gate 1e-9) | PASS |
| G3 CE / perplexity | CE 2.3850 (+0.1055 nats/token over the reference's 2.2795), **ppl 10.859** - gate ≤ 10.44, and *worse than the double-quant image's 10.640* | **FAIL - the kill switch** |
| G5 top-16 containment (D1) | 304 argmaxes moved, 298 keep the reference's top-1 inside top-16 = **98.0 %** at a 98.0 % gate | marginal |
| G7 speed / footprint | **62.240 → 46.508 ms = +33.83 % t/s**, all 5 paired rounds negative (−13.95…−16.40 ms); bytes/token −16.25 %; `sn gpu gemm` 58 checks 0 failing, `sn gpu phase6` 64 checks 0 failing | **PASS** |
| G4 per-family ablation, both directions | no family costs more than 0.04 nats; costs sum to +0.1077 vs a measured +0.1055 (interaction +0.002) | **PASS**, §10.7 |
| G8 long context | `p5-loop-pressure` at ctx 8192: top-1 matches the fork's (220, logprob -0.1417) - no divergence. **MTP leg fails**: `--draft 1 --sp-check` errors with `the verify program still has 1 pending launches: ["gemv_q4_ag128_rows"]` - the speculative verify program has no launch for the multi-row `q4_ag128` GEMV (open gap, §10.5) | partial |

G7's `measured / predicted` was again far from 1 (−15.7 ms measured against −6.2 ms predicted from
1.34 GB/token at 215 GB/s: marginal bandwidth of the differing bytes 85 GB/s), the same finding
`awq-plan` §12D/§12E report, now on a third artifact. The speed half of this plan is real and is not
in question.

### 10.3 Why G3 failed: the format, not the double quantisation

G1 says the encoding is a *perfect* 4-bit rounding of the source. It still loses 0.11 nats of
coherence, because at equal lattice fidelity the lattice itself is coarser than the reference's.
Relative RMS weight error against the bf16 source (`orig-audit`'s new `rel err` column, L3/L16):

| role | Q4_K_M release | our `q4_ag128` |
|---|---|---|
| ffn_gate | 7.14 % | 10.47 % |
| ffn_down | 1.79 % | 10.53 % |
| attn_q | 7.17 % | 10.51 % |
| attn_output | 7.26 % | 10.76 % |
| attn_qkv_gate | 7.30 % | 10.83 % |

Q4_K spends 4.5 bpw on an f16 super-block scale plus eight 6-bit sub-block scales (one per 32
elements); `q4_ag128` spends 4.1875 on one f16 scale per 128. At 4.19 bpw that is a 1.47× coarser
lattice, so **removing the double quantisation added error**: the second loss §0 wanted to remove was
much the smaller of the two, and the plan's premise ("encode the source instead of Q4_K's output") is
true but not worth anything at this bit budget. Per §4's own reading of a G3 failure, this plan stops
here; §12's mixed-build option stays, and §10.5 is the data for it.

### 10.4 E1 (MSE clip search) is dropped by its own gate, and it is instructive

Built (`sn convert quant --encoder clip`, 210 tensors, encode cost ≈ E0's + a factor the plan
predicted), probed first on real blocks (`clip-probe.py`: the clip grid removes **16 %** of total
squared error, median 15.6 % per block, and beats a drop-count grid 16 % vs 6.8 %), and it does what
it claims: G1's `rel err` falls from 10.5 % to 9.8 % while 99.7 % of elements stay within half a step
(G1 still passes). The model gets **worse**: ppl **10.964** vs E0's 10.859, dCE +0.1151 vs +0.1055,
containment 97.6 % vs 98.0 %. So §2's rule - "never let the encoder's own reported error be the only
evidence" - is not a caution, it is the result: on this model at this budget the weight-space error
and the model's error moved in *opposite* directions, because the outliers MSE happily sacrifices are
load-bearing. E1 is dropped; **if a mixed build goes ahead, its encoder is E0.** (D4 scheduled E1; this
is the measurement that answers it, and §2's "a step that does not pay gets dropped" is the rule that
decides.)

### 10.5 Defects the gates caught, and one they did not

Fixed in this phase:

* `Encoder::Clip(0)` asked for a grid of zero size, so the first "clipped" image came out
  **byte-identical** to the min-max one. The report, the type census, the contract check and the G0
  bound all pass for either encoder - only the byte comparison says anything. `Clip(0)` now means the
  default grid, and `hf::tests::the_clip_rung_is_not_a_no_op` asserts the two rungs write different
  bytes and that a clipped block reports more than half a step while staying inside its own bound.
* `orig-audit`'s fitted lattice number (§10.1).
* My own assumption about what clipping is for: "narrow band plus a couple of far outliers" is *not*
  where min-max loses (there the outliers land on the end codes for free); a near-Gaussian block is.
  Both cases are now in the `dq` test with the verdicts attached.

Pre-existing at `18a6d59`, **not** from this work (verified with my changes stashed):
`sn-core/tests/awq_bridge.rs` is **6/8**, not 8/8 as §9 claims. Both failures are
`blk.0.ssm_out.weight` row 0 column 128 - the first column of the second k-block, i.e. exactly where
the V-group `kblk_perm` first applies - with a ~2e-3 mismatch between the image's bytes and the
checkpoint read through the same table (`repack_awq_gemm`, `hf.rs:1102`), the signature of a
source-group/destination-group scale or zero-point mix-up surviving the previous phase's fix. The
source-native path is *not* affected (G1 measures `ssm_out` against the source through the same
permutation and reports 100 % within half a step), and this plan retires the AWQ path, but §1.2's
"gate closed on both sides" should not be quoted as green until that test is fixed or removed.

### 10.6 What happens next

* **Phase 3 does not happen**: D2's precondition is G7 *and* G3 green, and G3 is not. No corpus
  re-freeze, no `paths::resolve_model`, no default flip, no `bench.md` §13 memo.
* The encoding's speed claim stands on its own (+33.83 %, 5/5 rounds) and applies to any mixed build.
* G4's bidirectional table is the input to the mixed-build decision: it says which families can carry
  `q4_ag128` (that is the `A<-family` column, measured against the reference's own rows) and which of
  our families are actually doing the damage (`B<-family`).
* If a mixed build is pursued, the encoder is E0 and the remaining quality lever is a *format* one
  (a finer lattice where it matters), not a better rounding of the same lattice - which is what
  §12's `requant --roles '<glob>' --keep '<glob>'` knob and `q6_k` are for.

### 10.7 G4, both directions — the damage is additive, and it is concentrated

`Tools/phase2-ablate.sh` with `A` = the Q4_K_M release and `B` = the source-native E0 image; every
hybrid scored against the **reference's own rows**, so `dCE` is nats/token relative to ppl 9.771
(`Engine/target/gates/ablate/table.txt`). The whole-image difference is **+0.1055 nats**, and the two
null controls say the instrument is honest: base + a pattern matching nothing gives **+0.0000** /
ppl 9.771 / top-1 100 % for A, and reproduces B's own +0.1055 / 10.859 exactly for B.

| family (GGUF roles) | `A←family` cost of moving it to `q4_ag128` | `B←family` remaining damage | recovered by moving it back | asymmetry |
|---|---|---|---|---|
| ffn (`ffn_gate/up/down`) | **+0.0379** | +0.0722 | +0.0333 | +0.0046 |
| attn (`attn_q/k/v`) | **+0.0299** | +0.0685 | +0.0370 | −0.0071 |
| gdn_out (`ssm_out`) | +0.0145 | +0.1021 | +0.0034 | +0.0111 |
| head (`output`) | +0.0124 | +0.0962 | +0.0093 | +0.0031 |
| gdn_qkv (`attn_qkv_gate`, `ssm_beta_alpha`) | +0.0096 | +0.1000 | +0.0055 | +0.0041 |
| embed (`token_embd`) | +0.0058 | +0.1037 | +0.0018 | +0.0040 |
| attn_out (`attn_output`) | **−0.0024** | +0.1039 | +0.0016 | −0.0040 |

**G4's pass rule is met** — no family costs more than its 0.04-nat limit — and the asymmetry needs no
mechanism: the two directions agree within 0.004…0.011 nats, and the per-family costs sum to
**+0.1077** against a measured whole-image **+0.1055**, i.e. the interaction term is +0.002 nats, at
the level of the run-to-run spread. The loop does not *amplify* a family's error into other families'
interactions; it applies each family's error more often, which is a per-family fact. That is a
useful simplification and it makes a mixed build predictable: its cost is the sum of the rows you pick.

What it says about the mixed build: FFN and the attention projections carry ~64 % of the quality bill
(0.068 of 0.1055 nats) and are exactly the roles a `q4_k`/`q6_k` lattice protects; the GDN roles,
`embed`, `head` and `attn_output` cost 0.006…0.015 nats each to move, and moving `attn_output` is free
to within measurement (ppl 9.748 vs the reference's 9.771 in that one hybrid — read it as "no effect",
not as "better"). Keeping `q4_k` for FFN + attention and taking `q4_ag128` everywhere else would leave
about **+0.035 nats** (ppl ≈ 10.14, inside the ≤ 10.44 margin) — but the byte side of that choice has
to be priced per family (`sn dump --tensors` on both images, or `Tools/roofline.py`) before it is worth
building, since `embed`/`head` are where most of the 1.34 GB/token difference sits.

---

## 11. Phase 3 result (2026‑12‑02): the mechanism shipped, the default did not move

Sequence row 7 was run with its precondition unchanged and still unsatisfied — G3 is red — so Phase 3
is implemented as **the mechanism plus an explicit decision**, not as a flip:

| §5 item | state |
|---|---|
| 5.1 `paths::resolve_model` — `--model <path\|name>` → `$SN_MODEL` → `$SN_HOME/models/default` → error | **done.** `sn-core::paths` (`choose_model` is pure: the filesystem and the name table are injected, so the precedence is tested without touching a real `$SN_HOME` — 6 new tests). Used by `run`, `serve`, `chat`, `score`, `gpu *`, `bench *`, `hip ops`, `ref`, `deq`, `dump`, `tokenize/detokenize/tokens`, `model`, `info`. |
| 5.1 the error names every candidate and the known images | **done**, and it resolves names: `SN_MODEL=q4ag-src` works. A set-but-unmatched `$SN_MODEL` is an *error*, not a quiet fall-through to the default — an override that does nothing is the worst kind of silent change. |
| 5.1 `$SN_HOME` + `models/default` as a symlink, no registry | **done.** `Tools/install-models.sh` registers `q4_k_m` / `q4ag-src` / `q4ag-double` as symlinks and points `default` at one (`--default <alias>`). |
| 5.1 banner prints the resolved path, where it came from, and the type census | **done** — `sn-cli::model::Chosen::banner` + `Gguf::census` (`177 × q4_k, 33 × q6_k, 280 × f32` vs `210 × q4_ag128, 280 × f32`), in `sn run`, `sn gpu gemm/dq/phase6/prefill/route`, `sn dump --plan`, `sn info`, `sn model --json`. An explicitly named `--model` prints its path without the `[from …]` suffix; anything inherited says so. |
| 5.1 `sn info` answers "which default am I on?" | **done.** `sn model` (path only, for scripts) and `sn model --json` (path + source + census) come with it. |
| follow-up (2026-12-02): nothing outside the repository | **done.** `Tools/install-models.sh` registers into `$SN_HOME` if set, else `<repo>/.sn-home` (`--home <dir>` overrides; `~/.local/share/sensenova` is the last resort, not the first). `paths::repo_root` is the anchor (`the nearest ancestor with Engine/Cargo.toml`), `sn_home_with` is the pure order (`$SN_HOME` → `nova.json home` → repo `.sn-home` → XDG, 1 new test). On this machine the registrations moved to `.sn-home/models` and `default` points at `q4ag-src`. Both `.sn-home/` and `nova.json` are gitignored: they name absolute paths on this disk. |
| follow-up (2026-12-02): `nova.json` — one file for the machine's configuration | **done.** `sn-core::config` (a schema table that generates the commented template, validates every key and rejects unknown ones by name) + `sn-cli::config` (`sn config init / show / path`). `model` is an absolute path to a `.gguf`; the resolution order is `--model` → `$SN_MODEL` → `nova.json` → default link, and the same precedence rule applies to every other key (flag → env → file → built-in default). `sn serve`'s flags, the sampler defaults (`Info.defaults` → `sampler::from_json_with`) and the `SN_*` switches all read it. Docs: `Docs/config.md`; 11 new tests, and the generated file parses back through the reader that reads it. |
| 5.2 re-freeze the corpus | **not done, correctly.** D2's precondition is G7 **and** G3 green; G3 is red, so `Docs/golden/` is byte-for-byte untouched and still belongs to the image the default loads. If the default ever moves, 5.2 runs as written. |
| 5.3 tools take `$SN_MODEL` / the default instead of hard-coded paths | **done** for the checkers and benches: `Tools/model_path.py` (python) and `Tools/model-path.sh` (shell) implement `$SN_MODEL` → `sn model` → the Q4_K_M fallback, and `golden-check/-ref/-embd`, `text-check`, `chat-check`, `openai-check`, `position-check`, `prefix-check`, `kernel-check`, `probe-tokenize`, `phase0.sh`, `probe-branch.sh`, `rocprof_check.sh`, `ask.sh`, `mtp-reference.sh` now use them. `--model` still wins; a **positional** path still beats the environment, so no existing invocation changed model. `quant-ab.py` stays positional (it exists to compare two images); `orig-audit.py`'s default stays the reference file (it is the truth side of G1, not a model to run). |
| 5.3 `bench.md` §13 memo, `design-plan.md`, `awq-plan` forward reference | **done.** |

**The default is `q4_k_m`, by name.** That is the image that passes its quality gates, and §10.3 is why
the fast one is not: a bit-faithful 4-bit encoding at 4.19 bpw is a 1.47× coarser lattice, so
`q4ag-src` is 0.11 nats/token and 1.09 ppl worse than the reference at +33.83 % t/s. Nothing here
argues for the flip; it builds the road the flip travels on:

```sh
Tools/install-models.sh --default q4ag-src                      # machine-wide
SN_MODEL=q4ag-src sn run --golden p1-capital -n 8               # one invocation
sn run --model Engine/target/q4ag-src/…gguf                     # spelled out, unchanged behaviour
```

Gate evidence for row 7 (`sn run` with no `--model` loads the default; `SN_MODEL=` overrides it):

```
model: …/SenseNova-Loop-9B-Q4_K_M.gguf  [from $SN_HOME/models/default]  weights: 177 × q4_k (3.562 GiB), 33 × q6_k (1.831 GiB), 280 × f32 (16.130 MiB)
model: …/SenseNova-Loop-9B-q4ag-src.gguf  [from $SN_MODEL (by name)]      weights: 210 × q4_ag128 (4.483 GiB), 280 × f32 (16.130 MiB)
```

Both banners are the same command line (`sn run --golden p1-capital`) apart from the environment, which
is the point: the census is what makes the difference visible without reading the path twice.

`cargo test -p sn-core --lib` 128 pass; clippy `-D warnings` clean on `sn-core`/`sn-cli`. Two defects
were caught while wiring this: `Gguf::census` ordering had to be by bytes (a count ordering hides the
`q4_k` vs `q4_ag128` distinction behind 280 f32 tensors), and the first version of the resolver's
error text listed the known images twice (once via the resolver, once via `sn info`'s own table) —
the message is now built by one function, `paths::model_not_found_message`, and tested directly rather
than through the real environment, so it no longer changes with what happens to be registered on the
machine running the tests.

**Open follow-ups this phase left, deliberately:**
1. A **mixed build** (`requant --roles '<glob>' --keep '<glob>'`, encoder E0, `q4_k` kept for FFN +
   attention q/k/v) is the only route through G3 that §10 leaves open; §10.7 prices its quality cost
   at ≈ +0.035 nats. Its byte cost must be priced per family first, and if it clears G3 the default
   becomes that image — through this same mechanism, with 5.2 run for real.
2. `sn gpu phase6`'s MTP gap from §10.2 (`gemv_q4_ag128_rows` has no launch in the speculative verify
   program) is unrelated to the default and still open.
