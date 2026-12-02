# AWQ / safetensors support — research findings and implementation plan

*Research only: no engine code was changed to produce this document. Every number and every
"the file says X" below was measured off the two checkpoints on disk on 2026‑11‑29, with the
repository's own tools (`Tools/gguf_dump.py`, `Tools/tensor_census.py`) or throwaway stdlib‑only
Python. File:line references are to the tree as it stands today.*

Target artefacts:

| | |
|---|---|
| HF AWQ checkpoint | `/home/justin/Documents/AI/Models/SenseLoop/awq/` (3 shards, 5.588 GB) + `awq/mtp/` (487 MB) |
| GGUF we run today | `/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf` (5.819 GB) |
| second reader of the same arch | `Tools/llama.cpp-awq/LightLLM` (Python/Triton, CUDA‑only) — see Appendix A |

**Headline.** Support is a *loader + quant-type* job, not a model-semantics job: the graph, the
loop/mHC execution plan, the tensor roles and every kernel structure are identical. The two things
that actually differ are (1) where a tensor lives (name/index scheme, shards) and (2) how a weight
is encoded (4.156 bpw AWQ blocks instead of Q4_K/Q6_K super-blocks). Weight bytes per decoded token
drop **8.242 GB → 6.902 GB (−16.3 %)**, which moves the byte-bound floor from 38.3 ms to 32.1 ms per
step (215 GB/s, the achievable bandwidth in `Docs/design-plan.md` §5). Against the current measured
**62.065 ms/step, 16.11 t/s** (`Docs/bench.md` §8.8) that is **~+11 % end to end**, not +16 % — the
non-byte part of a step (~24 ms) does not shrink. Roughly **two thirds of the byte win is "stop using
Q6_K", not "use AWQ"**, and can be measured today with no SuperNova code — §2.3.

**Phase A ran on 2026-11-30 and the +11 % did not survive it.** The byte half of the model is exact
(re-encoding the checkpoint to all-Q4_K removed precisely the predicted 10.03 % of streamed bytes,
tensor by tensor), but the measured decode delta was **−1.44 ms of the −3.85 ms predicted** — *37 %
payout*, not 100 % (`Tools/quant-ab.py`, write-up `Docs/bench.md` §10). Re-scored at that payout this
plan's own byte win is worth **~+1–2 % decode, not +11 %**; §12A says what to build instead.
Everything below that paragraph is the research as it stood before the measurement — §2.1's arithmetic
is still right about *bytes* and wrong about *time*.

**Phase B ran the same day and its four gates pass.** The bridge is now engine code:
`sn convert hf`, `sn-core::{hf,safetensors,gguf::Writer}`, the private `q4_ag128` type, and
`Tools/{awq_ref,plan-diff}.py`. It produces a 4,852,323,840-byte image that plans, budgets and
resolves identically to the GGUF (§12B). The research text below is unchanged except for one
addition it missed — §4.4.

**Phase C closed the same day.** The encoding surface was already in place from B; what was missing
was the *device's* reading of it. `sn_dq_q4_ag` (§7) is a one-thread-per-element dequantiser in the
kernel image, `sn gpu dq` runs it over the uploaded bytes of every role's representative tensor, and
`Tools/awq-kernel-check.py` chains it to the engine's scalar oracle and then to `Tools/awq_ref.py`
over the same sample list: 120 rows / 614 400 values / 13 of 13 roles, bit-identical (§12C).

**Phase D ran the same day.** The six §7 kernels for `q4_ag128` exist, are registered under the names
the builders derive, and are gated: 138 checks / 0 failing on the image with `--rows 1,2,4,8`, plus
the two embedding gathers at a bit-exact gate (64 and 86 checks, 0 failing). The alignment question
§12C left open is answered with a third option that costs no bytes: the device layout *planes* each
row (`dq::q4ag_split`), which leaves `device_size`, the plan model and every byte figure in this
document untouched. Against the all-Q4_K image of the same model in the same session the GEMV is
19–57 % faster at the same pick on the wide shapes (`output` 172.2 → 269.8 GB/s), and the row GEMVs
keep the Phase 9 cost ratios; a narrow-shape finding about `pick_warps` is carried forward rather
than changed, because fixing it would move the GGUF path's launches too (§12D, §13).

---

## 1. What the checkpoint is (measured)

### 1.1 Files and inventory

```
config.json                 architectures Qwen3_5LoopForConditionalGeneration, model_type sensenova_loop
                            text_config.model_type qwen3_5_text  (the arch LightLLM models as qwen3_5)
model-0000{1,2,3}.safetensors + model.safetensors.index.json    1261 tensors
tokenizer.json / tokenizer_config.json / chat_template.jinja     248 044 tokens, 247 587 merges
generation_config.json      eos [248044, 248046], temp 1.0, top_p 0.95
mtp/config.json, mtp/*.safetensors                              the draft block, separate checkpoint
quantization_config         {quant_method awq, bits 4, group_size 128, zero_point true, version gemm,
                            lm_head true, embedding {bits 4, group_size 128, layout row_major},
                            modules_to_not_convert [model.visual, in_proj_a, in_proj_b, mhc_attn, mhc_ffn]}
```

Bytes by kind (from the shard headers, not the `total_size` metadata):

| kind | bytes | used by the engine? |
|---|---|---|
| trunk (`model.language_model.layers.*`, norms, `loop_gate`) | 3.619 GB | yes |
| embedding + `lm_head` | 1.057 GB | yes |
| vision tower (`model.visual.*`, 27 blocks, BF16) | 0.912 GB | **no** (Phase 10+ never implements vision) |
| `mtp/` directory (BF16, unquantized) | 0.487 GB | only if `--draft ≥ 1` |

dtypes present: `BF16 ×445`, `I32 ×404` (qweight/qzeros), `F32 ×210`, `F16 ×202` (scales).
**There is no `g_idx` tensor anywhere** → AWQ v1 packing, no activation-column permutation, group
`g` is simply `k/128` in natural order. Every `k` in the model (4096, 12288, 8192) is a multiple of
128 and every `n` a multiple of 8, so no padding rules are needed.

### 1.2 The two packings in one file (verified, not guessed)

`(k = in_features, n = out_features, g = 128, G = k/128)`.

**(a) `gemm` layout — every matmul, including `lm_head`:**

| tensor | shape | dtype |
|---|---|---|
| `X.qweight` | `[k, n/8]` | i32, 8 nibbles per word along **n**, LSB first |
| `X.qzeros`  | `[G,  n/8]` | i32, 8 zero-points per word along **n** |
| `X.scales`  | `[G,  n]`   | **f16** |

**(b) `row_major` layout — `embed_tokens` only** (`quantization_config.embedding.layout`):

| tensor | shape | meaning |
|---|---|---|
| `embed_tokens.qweight` | `[248320, 512]` | one row per token id, 8 nibbles per word along **k** |
| `embed_tokens.qzeros`  | `[248320, 4]`    | 32 group zero-points per row, packed 8 per word |
| `embed_tokens.scales`  | `[248320, 32]` | f16 |

So the *matmul* weights are column-major-packed (n contiguous) and the *embedding* is row-major
(k contiguous). The engine's whole weight world is k-contiguous (`TensorInfo.ne[0]` is the
contiguous extent, `dq::Mat::row_bytes`, `Docs/design-plan.md` §1). The embedding therefore
converts by an in-row nibble reshuffle; the matmuls need a real transpose. §5 turns that into the
whole design decision.

**Dequant formula — measured.** Unpacking group 0 of `layers.0.mlp.down_proj` and
`layers.3.self_attn.k_proj` (1024 values each) two ways:

```
w = (q - zp) * scale           mean 0.0001  std 0.0081   min −0.0230 max 0.0262
w = (q - (zp-8)) * scale       mean 0.0214  std 0.0087   min  0.0000 max 0.0525   (GPTQ convention)
```

Zero-points are **unsigned 0…15** and the GPTQ "minus 2^(b−1)" adjustment must **not** be applied
(matches `zero_point: true` in the config and `AWQW4A16QuantizationMethod` in LightLLM's
`lightllm/common/quantization/awq.py`). Bytes per weight: `4 + 16/128 + 4/128 = 4.15625 bpw` =
0.51953125 B/weight, i.e. **7.6 % smaller than Q4_K (4.5 bpw) and 37 % smaller than Q6_K (6.5625)**.

### 1.3 Tensor-name map (HF → the engine's role names)

`P = physical(il)` is `plan::physical()`, **not** `tensor_block(il)` — see §4.1.
Column "engine role" is the name `decode.rs`/`prefill.rs` already build (`format!("blk.{blk}.…")`).

| engine role (GGUF) | HF name | note |
|---|---|---|
| `token_embd.weight` | `model.language_model.embed_tokens.{qweight,qzeros,scales}` | packing (b) |
| `output.weight` | `lm_head.{qweight,qzeros,scales}` | **4 bit**; today `output` is Q6_K |
| `output_norm.weight` | `model.language_model.norm.weight` | f32 → f32 |
| `blk.P.attn_norm.weight` | `…layers.P.input_layernorm.weight` | f32 → f32 |
| `blk.P.post_attention_norm.weight` | `…layers.P.post_attention_layernorm.weight` | f32 → f32 |
| `blk.P.attn_qkv_gate.weight` | **concat** of `…linear_attn.in_proj_qkv` (8192 cols) + `…linear_attn.in_proj_z` (4096 cols) | the GGUF stores this pre-fused; HF ships two tensors |
| `blk.P.attn_q/attn_k/attn_v/attn_output.weight` | `…self_attn.{q,k,v,o}_proj` | q_proj carries the output gate, unchanged semantics |
| `blk.P.attn_q_norm/attn_k_norm.weight` | `…self_attn.{q,k}_norm.weight` | **BF16 → f32** |
| `blk.P.ssm_out.weight` | `…linear_attn.out_proj` | |
| `blk.P.ssm_beta_alpha.weight` | **concat** `…linear_attn.in_proj_a` + `in_proj_b` (32+32 cols) | **not quantized in AWQ** (BF16); today it is Q4_K |
| `blk.P.ssm_conv1d.weight` `[4,8192]` | `…linear_attn.conv1d.weight` `[8192,1,4]` | same memory order (4 contiguous), **BF16 → f32** |
| `blk.P.ssm_norm.weight` | `…linear_attn.norm.weight` | **BF16 → f32** |
| `blk.P.ssm_a`, `blk.P.ssm_dt.bias` | `…linear_attn.A_log`, `…linear_attn.dt_bias` | f32 → f32 |
| `blk.P.hc_attn_fn.weight/.bias` | `…mhc_attn.weight [8,8192]/.bias [8]` | f32 in both; HF's row-major `[8,8192]` **is** GGML's `[8192,8]` — no transpose |
| `blk.P.hc_ffn_fn.weight/.bias` | `…mhc_ffn.*` | idem |
| `blk.56.nextn.eh_proj.weight` | `mtp/mtp.fc.weight` `[4096,8192]` | **BF16** (§11) |
| `blk.56.nextn.enorm/hnorm/shared_head_norm.weight` | `mtp.pre_fc_norm_embedding` / `pre_fc_norm_hidden` / `main_norm` | BF16 → f32 |
| `blk.56.attn_*/ffn_*` | `mtp/mtp.layers.0.self_attn.*`, `mtp.layers.0.mlp.*` | BF16, unquantized |
| — | `model.language_model.loop_gate.logits` | present, `loop_settings.use_gate = false` → unused (§4.3) |
| — | `model.visual.*` | unused (§4.3) |

No engine tensor is *missing* from the AWQ checkpoint. Nothing in the engine's forward needs new
math. Confirmed against the second implementation: LightLLM's
`qwen3_5/layer_weights/transformer_layer_weight.py::_split_linear_in_proj_qkv` splits the same
`in_proj_qkv` into q/k/v with `qk_dim=2048, v_dim=4096` and loads `in_proj_a/b` separately as
BF16 exactly because they are in `modules_to_not_convert` ("mixed-precision AWQ checkpoints", the
fork's HEAD commit `2deff67ca`).

### 1.4 `config.json` → `Hyperparams`

`Hyperparams::from_gguf` (`sn-core/src/plan.rs:141`) needs a sibling `from_hf_config`. Every key
has a source; four need a derivation:

| GGUF key (`sensenova_loop.*`) | HF source | derivation |
|---|---|---|
| `block_count` (57) | `text_config.num_hidden_layers` (32) + `loop_settings.eval_count` (2) + `mtp/` | `n_layer_all = start + (end-start)*eval_count + (L-end) + n_nextn` = 4 + 24·2 + 4 + 1 |
| `loop.count` (2) | `loop_settings.eval_count` (2) | direct; LightLLM's `sensenova_loop/config.py::get_loop_layer_indices` computes the same 56-visit list |
| `attention.recurrent_layers` (57 bools) | `text_config.layer_types` | `linear_attention → 1`, expanded over the visit list (`plan.rs:215` already accepts the array; the `full_attention_interval` fallback also matches) |
| `rope.dimension_count` (64) | `head_dim × partial_rotary_factor` = 256 × 0.25 | |
| `rope.dimension_sections` `[11,11,10,0]` | `rope_parameters.mrope_section` + a trailing 0 for the text axis | `plan.rs` `check_dims` requires `2·sum == n_rot` |
| `context_length` (524 288) | `max_position_embeddings` (262 144) | the GGUF's number is `original × yarn factor (2.0)`; an HF reader must make the same choice, and the mismatch is a foot-gun |
| `nextn_predict_layers` (1) | *not in the main config* (`mtp_num_hidden_layers: 0`); it is `1` in `mtp/config.json` | must come from the presence of the `mtp/` directory or a flag |
| `ssm.*`, `mhc.*`, `feed_forward_length`, `attention.head_count*`, `layer_norm_rms_epsilon`, `rope.freq_base`, `rope.scaling.*` | `text_config`, top-level `mhc` block | direct (`mamba_ssm_dtype: float32` agrees with the engine's f32 GDN state) |
| `general.file_type` → `quant_label` | `quantization_config` | report `AWQ-4B g128 (zp)` |

`loop_settings.counts: [2]` is a second, redundant field for the same thing (LightLLM ignores it,
uses `eval_count`); treat `eval_count` as authoritative and reject a disagreement.

### 1.5 Tokenizer and chat template

* `chat_template.jinja` is **byte-identical** to the GGUF's `tokenizer.chat_template` (7756 bytes,
  sha256 `a4aee8afcf2e0711…` both). `sn-core::chat` needs no change beyond reading the file.
* `tokenizer.json`: `model.type = BPE`, `byte_fallback = false`, merges **247 587** pairs — the same
  count as `tokenizer.ggml.merges`, and the token strings are *already* in GPT-2 byte space, so
  ids 0…248 043 agree with the GGUF directly (spot-checked at ids 0–20, 100 000–100 010, the tail,
  and all the chat specials). No byte-space conversion is needed.
* Differences to handle: HF has **248 044** tokens, the GGUF **248 320** (= `vocab_size`, the extra
  276 ids are `[PAD…]` synthesised by the converter) — `Vocab::vocab_size` must come from
  `config.vocab_size`, and `lm_head` really has 248 320 rows. HF has no `token_type`; the 33
  `added_tokens` (`special: true`) are the specials, everything else is NORMAL/BYTE by whether the
  piece is a single byte-space character. `pre_tokenizer` is the Qwen2 regex the engine already
  implements for `tokenizer.ggml.pre = qwen35`, and `normalizer: NFC` matches the GGUF's
  `tokenizer.ggml.normalizer.nfc = 1` (recorded, not applied — `Vocab::nfc`).

So: reading `tokenizer.json` with `sn-core::json` + a `Vocab::from_hf_dir` is ~150 lines and needs
no changes to `bpe.rs`, `text.rs`, `stop.rs`, or the serving surface. A cheaper interim option is
to keep taking the tokenizer from the GGUF (`--tokenizer-gguf`), since the two vocabularies are the
same.

---

## 2. What support would buy, measured

### 2.1 Weight bytes per decoded token (same plan, same visits, only the encoding changes)

Method: every GGUF tensor's element count × its plan visit count (blocks 4…27 twice, blocks 52…55 and
0…3 once, block 56 zero times for plain decode), then re-costed at 0.5227 B/weight for the new
internal 4-bit block (§6), 0.5625 B for the all-Q4_K counterfactual, and 4 B for the tensors AWQ
leaves unquantized. `token_embd` is a one-row gather, so it contributes 2.3 KB → 2.1 KB, not a
matrix; `SN_ROWS`/MTP bytes are excluded (draft off).

| streamed per token (MB) | weights | today (Q4_K+Q6_K) | all-Q4_K (§2.3) | AWQ-4B native |
|---|---|---|---|---|
| `ffn_gate` + `ffn_up` | 5637.1 M | 3170.9 | 3170.9 | 2950.7 |
| `ffn_down` | 2818.6 M | 1909.9 | 1585.4 | 1475.3 |
| `attn_qkv_gate` | 2113.9 M | 1422.7 | 1189.1 | 1106.5 |
| `output` (head) | 1017.1 M | 834.4 | 572.1 | 532.4 |
| `attn_q/k/v/output` | 822.1 M | 468.9 | 462.4 | 430.3 |
| `ssm_out` | 704.6 M | 396.4 | 396.4 | 368.8 |
| routers, norms, conv, `ssm_beta_alpha`, `ssm_*` | 19.2 M | 38.8 | 38.8 | 38.3 |
| **total / decoded token** | | **8241.8** | **7415.1** | **6902.4** |
| byte-bound floor at 215 GB/s | | 38.3 ms | 34.5 ms | 32.1 ms |
| that floor alone as t/s | | 26.1 | 29.0 | 31.2 |
| **+23.8 ms of measured non-byte step cost** | | **62.1 ms ≈ 16.1 t/s (measured)** | 58.3 ms ≈ 17.2 t/s | 55.9 ms ≈ 17.9 t/s |

Two notes on arithmetic already in the repository:

* `Docs/design-plan.md` §5 reports **8.814 GB/token**, computed as stored bytes × 1.52. That counts
  the whole `token_embd` matrix (572 MB) as streamed, which it is not (one row per token), and
  rounds the FFN to 4.85 GB where the exact figure is 5.08 GB. The corrected figure is **8.242
  GB/token**, and the byte-bound ceiling on this card is **26.1 t/s**, not 24.4. **Fixed 2026-11-30**
  in `sn-core::budget` + `Tools/roofline.py` (the gather is a first-class row of the budget now,
  `--gather-rows` for an N-row verify pass) and in §5 of the design plan.
* The last row is the honest expectation as it was written: our measured step is 62.065 ms and the
  byte-bound floor is 38.3 ms, so ~24 ms/step is not paid for by weight bytes and an AWQ path does not
  touch it. The ceiling rises by 19 % while the achievable rate rises by ~11 %.
* **Measured 2026-11-30, that last row was still optimistic.** The all-Q4_K column was realised
  end to end (7.415 GB/token, to the byte) and delivered **+1.9–2.6 %, not +6.4 %**: the removed bytes
  were being paid for at ~575 GB/s, not at 215. Scaling the same 37 % payout onto this table's AWQ
  column gives **~+1–2 % for 6.902 GB/token**, and that is the number the remaining phases have to be
  judged against (`Docs/bench.md` §10).

Stored weight slab: today 5.808 GB → an AWQ-backed slab ~4.85 GB (of which ~0.14 GB is the bf16→f32
expansion of `ssm_beta_alpha`/conv/norms). That also buys KV/GDN cache headroom on the same card,
which `Docs/design-plan.md` §3 treats as a constraint.

### 2.2 What this does *not* buy

* Prefill is compute-bound, not byte-bound (`Docs/bench.md` §7): a smaller weight is not a faster
  GEMM. AWQ blocks are *simpler* to decode than Q4_K super-blocks (no 6-bit scale pairs, no
  low/high nibble split), so the GEMM dequant cost should drop slightly — but the ≥300 t/s prefill
  line stays open regardless.
* Quality is a different question from speed. The AWQ checkpoint is a separately calibrated model;
  `Docs/golden/*` and every cross-engine token comparison stop applying to it (§8).

### 2.3 Do this first, for free: separate "AWQ" from "4 bit everywhere"

> **Done 2026-11-30 (§12A; `Docs/bench.md` §10).** The file is
> `Engine/target/phase-a/SenseNova-Loop-9B-Q4_K.gguf` — 26 s with the fork's `llama-quantize --pure
> --allow-requantize … Q4_K`; 490 tensors, 5.190 GB stored, 7.415 GB/token streamed, i.e. the §2.1
> column to the byte. Measured with `Tools/quant-ab.py`: **+1.9–2.6 % t/s, not +6.4 %** — the byte
> model paid out 37 % of itself — plus 0.62 GB of VRAM back. Output identity over 64 greedy tokens:
> 12/65, 4/65 and 65/65 tokens matching on three corpus prompts, i.e. a different model and the
> corpus would have to be re-frozen; a real quality measure was not run.

Most of the −16 % is the Q6_K blocks (`ffn_down` ×15, `attn_qkv_gate` ×12, `attn_v` ×5, `output`):
re-encoding everything at plain Q4_K alone takes 8.242 → 7.415 GB/token, i.e. **10 of the 16
percentage points**. `llama-quantize SenseNova-Loop-9B-Q4_K_M.gguf out-q4k.gguf Q4_K` (the fork can
read this GGUF) and then `sn run --model out-q4k.gguf --bench 30` measures that step **with zero
SuperNova code**, and simultaneously tells us whether the model still says useful things at 4-bit
everywhere. AWQ's remaining 6 % plus its calibrated (per-group, zero-point) encoding and a
bit-faithful reading of an officially released checkpoint are what the extra work buys on top.

---

## 3. Where the engine is GGUF-shaped today

Format-agnostic already (no change needed): the execution `Plan` (it consumes `Hyperparams`; only
`from_gguf` is GGUF), the arena/slab model, `program.rs`, the graph capture, the sampler, the GDN
and attention kernels, the cache layout, the OpenAI surface.

GGUF-shaped, i.e. the actual surface an AWQ path must provide:

| site | what it assumes |
|---|---|
| `sn-core::gguf::Gguf` | one file, one `data_start`, one contiguous data section, `tensor_data(t)` borrowed out of the mmap |
| `sn-core::plan::Hyperparams::from_gguf` | metadata keys (§1.4) |
| `sn-core::budget::build(plan, g)` | every tensor in the file is attributable to a visit or a known role, **else it errors** |
| `sn-core::dq::Mat` (`row_bytes`, `row`, `dot_row`) | k-contiguous block rows; `supported_by_reference` = f32/f16/q4_k/q6_k |
| `sn-core::forward::RefModel::new(plan, g)` | the CPU oracle reads weights through `Mat::by_name(g, …)` |
| `sn-core::vocab::Vocab::from_gguf` | `tokenizer.ggml.*` |
| `sn-hip::Substrate::upload_weights` (`lib.rs:321`) | walks `g.tensors()` in ascending-offset order, computes `dq::device_size(t)`, one `hipMemcpy` per tensor, optional repack (**this is the hook**: `q6k_pad` is exactly a repack that grows a tensor from 210→224 B per super-block) |
| `sn-hip::Substrate::{weight_offsets, weights_addr}` (`lib.rs:412/417`) | a GGUF-offset → device-offset map; `driver.rs:303-318` rebuilds it keyed by **tensor name** and hands programs a `resolve(name) -> (device_offset, type_name)` closure |
| `sn-hip::gemm::{MATMUL_ROLES, model_shapes, dtype_of}` (`gemm.rs:53/118/129`) | role names are GGUF names; `dtype_of` knows only f32/q4_k/q6_k |
| `sn-hip::decode::…let t = \|role\| format!("blk.{blk}.{role}")` (`decode.rs:626`), `prefill.rs`, `check.rs:643/716/752` | build GGUF names, then resolve them through that closure; `check.rs` also reads **host** bytes of `hc_*_fn` |
| `sn-hip::kernels::DType` (`kernels.rs:18`) | F32/F16/Bf16/Q4K/Q6K/Any |
| `sn-hip::driver` `SN_VERIFY_WEIGHTS` | compares device bytes at the resolved address with the file's bytes |
| `sn-cli::{main,run,chat,gpu,hip,text,serve}` | `Gguf::open(path)` is the model entry point |

The important observation: **the device side is already name-and-byte-offset based, and a repack hook
already exists.** Nothing downstream of `upload_weights`/`resolve` needs to know where the bytes came
from. What is missing is (a) a thing that produces `TensorInfo`s + host bytes for safetensors, and
(b) an element type the kernels understand.

---

## 4. The three mismatches that actually bite

### 4.1 Loop block numbering — `tensor_block` is GGUF's, not the checkpoint's

`Plan` deliberately encodes GGUF's storage convention: blocks 0…27 are stored under their own index,
physical 28…31 are stored at `blk.52…55`, MTP at `blk.56`, and `Exec::tensor_block` is "the GGUF
block this visit reads" (`plan.rs:435-440`, `plan_gates.rs:248` asserts
`logical 30 → physical 6 → tensor_block 6`). The HF checkpoint has no such trick: it stores each
physical layer exactly once under `layers.{P}` and the loop is a *runtime* re-run (LightLLM
`_init_weights` allocates `num_physical_layers` weight objects and aliases them into
`trans_layers_weight`; caches stay per execution — the same split our `cache.rs` uses).

Consequence: role names must be built from `exec.physical`, not `exec.tensor_block`. The clean fix is
to stop calling the concept "GGUF block": add `Plan::weight_slot(il)` (=`physical` for the trunk, the
MTP index for `mtp`) and let the *loader* decide how a slot becomes a name — `fn tensor_name(&self,
slot, role, kind)` moves from `plan.rs` (GGUF form) into the two readers. Caches, KV strides, and
`budget.rs` keep using logical/physical indices exactly as now.

### 4.2 Sharded data section

Three safetensors files ⇒ three data sections. `TensorInfo.offset` today is a single file-relative
offset and the "upload the whole data section once" property (`arena.rs` header, `Gguf::data_section`)
depends on it. Keep it by making the *manifest* authoritative: the loader emits
`TensorInfo { name, ne, ty: internal_id, offset: <offset inside the device slab> }` directly,
computed the way `upload_weights` already computes it (§5), and the shards become an input detail.
`safetensors` itself is trivial to read dependency-free: `u64 header_len`, JSON header
(`{name: {dtype, shape, data_offsets}}`), then `data_start = 8 + header_len` aligned to nothing
(`index.json` gives the shard per tensor). ~120 lines, mirroring `gguf.rs`'s structure, and the
header can be parsed with the existing `sn-core::json`.

### 4.3 Tensors that are BF16, unquantized, or not used

* BF16 where the engine's kernels take `const float*`: `ssm_norm [128]`, `q_norm/k_norm [256]`,
  `conv1d [8192,1,4]`, the MTP norms, `mtp.norm` is f32 while its peers are bf16. All tiny
  (≈ 8 MB total) → **convert to f32 during the load repack**, so every existing elementwise kernel
  and `Mat::row_f32` keeps working.
* Unquantized where the GGUF is quantized: `in_proj_a/in_proj_b` (→ `ssm_beta_alpha`) stay BF16
  because of `modules_to_not_convert`. Cost of the f32 conversion: 1.05 MB/layer × 24 = 25 MB stored,
  +44 MB streamed per token (= 0.6 % of the total) — acceptable, and it *raises* fidelity over
  today's Q4_K. (Self-quanthoing those two to the internal 4-bit type is an optional
  later optimisation; it is also the cheapest way to shrink the MTP block, §11.)
* Present but unused: `model.visual.*` (0.912 GB) and `model.language_model.loop_gate.logits`
  (4096 f32, `loop_settings.use_gate = false`). `budget::build` **errors on unattributed tensors**,
  so the manifest must classify them explicitly (`unused/vision`) and report the count — the same
  "silently unattributed tensor = silently wrong roofline" rule that made `budget.rs` strict.

### 4.4 The GDN per-head vectors change order *and* meaning (found while building B)

`linear_attn.A_log` → `ssm_a` and `linear_attn.dt_bias` → `ssm_dt.bias` are the only tensors where
the two formats do not agree on what the bytes mean:

* **Order.** The checkpoint lays both out group-major, `[n_groups, heads_per_group]`; the engine's
  reader indexes them by head, so the reference GGUF holds the transpose. Measured on blocks 0, 1, 2
  and 4, for both vectors, the permutation is identical:
  `engine[i] = checkpoint[(i % groups) * (n / groups) + i / groups]` with `groups = 16`, `n = 32`.
  The multisets are equal, which is why a numeric spot check on magnitudes passes and the model is
  still wrong.
* **Meaning.** The checkpoint stores the log; `forward.rs` documents `ssm_a` as stored
  `−exp(A_log)`, and the reference file indeed holds `−exp(A_log)` (`−exp(−2.656) = −0.0702`).

Both are applied by `hf::repack_gdn_vector` and held by
`tests/awq_bridge.rs::gdn_vectors_arrive_in_the_engines_convention` (bit-identical for `dt_bias`,
5e‑16 relative for `ssm_a`). Nothing else in the map needs a transform: the tensors AWQ leaves
unquantized are byte-identical to the reference file's.

---

## 5. Two ways in; recommendation

**S1 — convert to an engine-native image, then change nothing else (recommended first step).**
A `sn convert hf --in <dir> --out <file>` (or `Tools/awq_to_gguf.py`, stdlib-only, matching the
other Tools/) that does §1.3's name map, §1.4's metadata synthesis, §1.5's tokenizer tables, and
re-encodes AWQ blocks into one new element type (§6). Output: a GGUF-shaped file using a private type
id (say 60, `q4_ag128` — deliberately not llama.cpp-readable, so nobody mistakes it for a normal
GGUF). After that, `Gguf::open` works, the whole gate suite (`--verify-sweep`, `SN_VERIFY_WEIGHTS`,
the CPU oracle, `real_model.rs`, `chat-check.py`) works on the new weights unchanged, and the only
engine work is **one qtype + its kernels + its oracle**. Cost: one 4.8 GB artefact on disk, and one
conversion run.

**S2 — a native `Safetensors::open(dir)` inside the engine.** Same manifest object; repack happens in
`upload_weights` (it already does a per-tensor host loop, `q6k_pad` is the precedent). No extra disk.
Needed eventually (a user downloading a checkpoint should not have to pre-convert), and it is a
mechanical follow-on once S1 proves the encoding. S2 must keep the memory profile legal: this card
cannot hold 5.6 GB of checkpoint bytes *and* 4.8 GB of repacked slab at the same time, which rules
out "bulk-copy the shards, then repack on device" and rules in the existing streaming shape —
per-tensor host read → repack → one `hipMemcpy`, with a `std::thread` pool over tensors.
*(Phases B–E ran S1. S2 is specified in full as §12 Phase F, including the one sub-step that is worth
doing before the rest of it.)*

Both share the same `Model` seam: `tensors()`, `tensor_data(name)`, `kv/config`, `vocab`. Keep the
GGUF reader as one implementation of it rather than repainting every call site; `sn-hip` only ever
touches it through `upload_weights`, `model_shapes`, and `resolve`.

Not recommended: keeping AWQ's column-major packing on the device and writing a second kernel family
(n-major accumulate, one packed word per lane, x broadcast through LDS). It avoids the transpose, but
it does not fit the `warps_per_row` / `_rows` / pair-fused / norm-folded structure the decode path is
built on (§7), so it multiplies the kernel surface instead of shrinking it.

---

## 6. The internal element type (`q4_ag128`)

One super-block = 128 k-contiguous weights:

```
 64 B   128 nibbles, k order (unsigned 0..15)
  2 B   f16 scale           (the checkpoint's scale, copied bit-for-bit)
  1 B   zero point, 0..15   (kept as a byte, not packed: a 0.5 B packed field would cost
                            bit-twiddling in the inner loop for 1/256 of a byte)
= 67 B / 128 weights = 4.1875 bpw = 0.5227 B/weight (+0.6 % vs the checkpoint's 4.156)
```

* `row_bytes() = ne0/128 * 67`, `device_size(t) = n/128*67`, and `qtypes::bytes_for_n` accepts it.
* Dequant is `(i32(q) - i32(zp)) * f32(f16(scale))`, accumulated in f32 — exactly the existing
  contract ("quantised weights, f32 accumulation", design-plan P3), and the value is **exactly** the
  checkpoint's own dequantised value, so nothing is re-quantized and the conversion is bit-faithful.
* Why not reuse an existing GGML type: Q4_K cannot hold these values (its `d`/`m` are 6-bit
  quantised); Q4_1 (32 elements, f16 scale + f16 min) would need each scale copied 4× (4.5 bpw) and
  rounds `min = −zp·s` to f16 — lossy. A private type is both exact and cheaper.
* It is strictly simpler to decode than Q4_K, so `sn_gemv_q4_ag` should be at least as fast per byte
  as `sn_gemv_q4_k` (which is already at bandwidth, `Docs/bench.md` §5).
* **The file layout and the device layout are not the same layout** (phase D, §12D). Nothing about a
  block changes; a row is *reordered* — the 64-byte nibble planes of its blocks first, then its
  3-byte headers (`dq::q4ag_split`) — because 67-byte blocks leave no vector load aligned, and
  planes are the one fix that costs no bytes. `row_bytes`, `device_size`, `bytes_for_n` and every
  byte count in this document are the file's and stay exactly as written here.

Register it in `sn-core::qtypes` with a private id and a `name() == "q4_ag128"`, and in
`sn-hip::kernels::DType::Q4Ag`, plus `gemm::dtype_of("q4_ag128")` and `dq::supported_by_reference`.

---

## 7. Kernel / oracle surface to add

Everything is a mechanical sibling of an existing kernel; the argument lists are the ABI those phases
already fixed, so geometry stays an argument, not a specialisation.

| new | sibling | why |
|---|---|---|
| `sn_gemv_q4_ag`, `sn_gemv_q4_ag_rows` (`SN_ROWS_CASE` — keep `float acc[N] = {0.0f};`, see the Phase 9 lesson) | `sn_gemv_q4_k`, `sn_gemv_q4_k_rows` (`phase5.hip:308/594`) | decode + multi-row (MTP) |
| `sn_gemv_q4_ag_pair` | `sn_gemv_q4_k_pair` (`phase5.hip:330`) | `ffn_gate`+`ffn_up` fusion |
| norm-folded variants | the `norm_into_gemv` paths in `decode.rs:1469` | Phase 7 fusion must not silently turn off for the new type |
| `sn_gemm_q4_ag` | `sn_gemm_q4_k` (`phase5.hip:805`) | prefill |
| `sn_row_gather_q4_ag`, `_rows` | `sn_row_gather_q4_k` (`phase6.hip:111`), `_rows` (`phase8.hip:122`) | token embedding gather (4-bit head/gather changes the row stride: 4096 weights = 32 blocks = 2144 B vs Q4_K's 2304 B) |
| `sn_gemv_f32` stays | — | for the f32-converted `ssm_beta_alpha`, routers, conv |
| `dq::q4ag_dequant` / `q4ag_dot` / `q4ag_pad`-style packer, `Mat::row_bytes` arm | `dq::q4k_*` (`dq.rs:383-451`) | the CPU oracle and the check harness |
| `sn_dq_q4_ag` — the device-side scalar dequantiser, **added in phase C** | nothing; it is the *reference*, one thread per element, byte loads only | `sn gpu dq` / `Tools/awq-kernel-check.py`: the bytes on the device must mean what the oracle says they mean, before a fast kernel exists to be blamed |
| a new `.hip` translation unit or an extension of `phase5.hip`, plus `Tools/build-kernels.sh` | — | the fatbin list is globbed, but `kernels.rs` registration and the `phase10.fatbin`-sorts-first trap mean the loader must select images by name, not by order |

`gemm::MATMUL_ROLES` does not change (same 13 roles). `model_shapes` gains the new dtype —
**already done in phase B** (`DType::Q4Ag`, `gemm::dtype_of("q4_ag128")`, `check::dtype_name`), which
is why `sn gpu gemm --model <awq-image> --roles` resolves 13 of 13 today and stops only at kernel
lookup; `--roles` is the fast feedback loop for this phase (no launches, no uploads). What phase D
adds is the registry entries, so `Phase5::gemv_for(Q4Ag)` / `gemm_for` / `gemv_rows_for` resolve;
`sn bench gemm --verify-sweep` then covers the type automatically, which is what caught the Phase 9
defect.

**Built in phase D (§12D), with one correction to this table's plan.** The six names exist and are
registered — but under the **qtype-derived** names the builders already derive (`gemv_q4_ag128`,
`gemv_q4_ag128_rows`, `gemm_q4_ag128`, `gemv_q4_ag128_pair`, `sn_row_gather_q4_ag`,
`sn_row_gather_q4_ag_rows`), because `decode::Builder::gemv` resolves `gemv_{ty}` from the element
type the file stores; a per-type branch at every call site would be a regression, not an
implementation. Extending `phase5.hip` rather than adding a TU was the right call both for the reason
§7 gives (the loader selects images by name) and for one it did not: `sn_q4ag_row_dot_n` belongs next
to the two row dots it is modelled on, and the shared `sn_gemm_body` / `sn_row_group_sum` /
`sn_norm_scale` helpers need no second copy. The "norm-folded variants" row is not a kernel either:
the row dot takes the `norm_w`/`eps` pair the Q4_K one takes, so the Phase 7 fusion works for the
type and is gated separately.

---

## 8. Numerics and gates — what stops applying

* **Bit-identity to the current model is impossible and must not be attempted**: the AWQ checkpoint is
  a different quantization of (probably) the same BF16 weights, and it re-quantizes the head and the
  embedding. `Docs/golden/expected.tsv`, the `--ref-tokens` comparisons against the fork, and
  `Tools/chat-check.py` stay valid for the GGUF path only.
* **The strong gate carries over unchanged under S1**: GPU-vs-CPU-oracle agreement (currently 1.7e‑10
  end to end, `Docs/design-plan.md` Phase 8). Both sides read the same image through the same
  `Mat`/`q4ag` decoder, so it validates the kernels, not the checkpoint.
* **New gate for the encoding itself**: a stdlib-only `Tools/awq_ref.py` that walks the shards,
  dequantises chosen tensors/groups with the §1.2 formula, and writes rows for
  `Tools/golden-check.py`/`kernel-check.py`. Dequant is bit-exact by construction, so the check is
  equality on the first N values per block, not a tolerance — that is a stronger check than anything
  the Q4_K path has.
* **New end-to-end gate**: a frozen AWQ token corpus (the existing `Tools/gen-chat-corpus.py` /
  `talk.py` machinery) with per-prompt expected top-1 sequences produced *by this engine* and
  re-frozen once; plus a quality comparison against the GGUF path (perplexity on the corpus, or the
  `openai-check.py` task suite) so "AWQ is faster" is never claimed without "and here is what it
  costs in output quality".
* `--sp-check` (Phase 9) and `sn gpu gemm --rows 1,2,4,8` should be re-run over the new type: the
  row-GEMV class is where a new encoding most often goes wrong (uninitialised accumulators,
  group-boundary handling at `k = 12288`, `n/8` strides).

---

## 9. Load-time cost and memory

* Transposing every matmul's nibbles (≈ 4.5·10⁹ weights) on one host thread is tens of seconds;
  per-tensor over `std::thread::available_parallelism()` it is a few seconds. It must be streamed
  per tensor (see S2's memory argument) and reported with a progress line, like the Q6_K pad is.
* The f32 conversions (§4.3) are copies; the embedding conversion is an in-row nibble reshuffle
  (no transpose), which is why the head is cheap and the trunk is not.
* Device budget: weight slab ~4.85 GB (today 5.81 GB), so ~0.96 GB comes back for KV/GDN caches,
  which is where `Docs/design-plan.md` §3 says the 32 k question is decided.

---

## 10. MTP block (`--draft ≥ 1`)

The draft block ships as a **separate checkpoint** (`mtp/`) with its own `config.json`
(`mtp_num_hidden_layers: 1`, `full_attention_interval: 1`) and **nothing quantized**: 487 MB BF16 —
`mtp.fc.weight [4096,8192]`, a full attention block, a full FFN, and four norms. Two consequences:

1. `n_layer_nextn` cannot be read from the main config; the loader must see `mtp/` (or take a flag).
2. Reading it as f32 costs 973 MB stored and ~3.5× the draft weight bytes per cycle (today's
   `blk.56.*` is 138 MB Q4_K). Given Phase 9's measured economics (`--draft 1` is 0.96× on this
   card), that would kill the draft outright. Recommendation: **self-quantize the MTP block into the
   same `q4_ag128` blocks at load** (the loader needs a quantizer for that anyway, and it only
   touches draft quality → acceptance rate, never output correctness), and keep its norms as f32.

---

## 11. Open questions / risks, to be closed by measurement

| # | risk | how it gets closed |
|---|---|---|
| 1 | ~~Is the AWQ checkpoint the *same* base model as the GGUF?~~ **Closed by measurement, §12G: no.** | Measured against the bf16 source (`Tools/orig-audit.py`): the Q4_K_M release sits on the 4-bit floor of the checkpoint (99.5 – 99.7 % within half a lattice step), the AWQ release does not (13 – 18 %, corr 0.24, and no k/nibble layout explains it). Not recoverable by any convention or bridge change. |
| 2 | `context_length` 524 288 vs `max_position_embeddings` 262 144 (yarn 2.0) | Pick one rule, assert it in `check_dims`; the two paths must not disagree about RoPE. |
| 3 | bf16 → f32 for conv/norms/`beta_alpha` changes values the golden corpus was built on | Expected and fine; re-freeze AWQ golden data (§8). |
| 4 | `ssm_beta_alpha` at f32 costs +44 MB/token | Measure; if it matters, self-quantize it (it is 4096×64). |
| 5 | 4-bit `lm_head` and 4-bit embedding (today Q6_K/Q4_K) | Watch the sampled-token agreement on the corpus; the head is 0.53 GB/token of the win, so it is the part worth keeping — but it is also where a bad quantisation shows up first. |
| 6 | Load time and host memory for the transpose | `SN_LOAD_TRACE=1`-style report: per-shard bytes, per-role repack ms, peak RSS. |
| 7 | Two `loop_settings` count fields (`counts` vs `eval_count`) | Accept `eval_count`, reject a mismatch. |
| 8 | Vision tensors | Explicitly unused-classified, never loaded; a future vision phase reopens this. |

---

## 12. Phased plan (each phase has a machine-checkable gate)

**A · Measure the ceiling before writing code (½ day, no engine change).** — **DONE 2026-11-30, GATE
NOT MET.**
`llama-quantize --pure --allow-requantize … Q4_K` + paired `sn run --bench` A/B + `sn bench gemm
--verify-sweep` on the result. Tool: `Tools/quant-ab.py`. Full write-up: `Docs/bench.md` §10. Gate: a
measured t/s delta within ±10 % of the predicted +6.4 % end to end.

* **Byte model: exact.** 8.242 → 7.415 GB/token (−10.03 %) per tensor, as §2.1 predicted; `sn dump
  --plan` and `Tools/plan-check.py` pass on the new file; `sn bench gemm` 58 checks, 0 failing.
* **Throughput: 0.37 of the prediction.** Paired rounds put the median step at 63.3 → 62.1 ms
  (every round but one negative): measured −1.30/−1.44 ms against −3.845 ms at 215 GB/s, and −2.94 ms
  even at the 281.6 GB/s this card's own read reference measures. Marginal bandwidth of the removed
  bytes: 575–638 GB/s.
* **Where it breaks:** per class, `ffn_down` (−1.37 measured vs −1.51 predicted) and the head (−0.94
  vs −1.22) follow the model; `attn_qkv_gate` does not (−0.30 vs −1.09). Standalone the *same*
  kernels convert the same bytes into time faithfully (Q4_K is 30 % faster than Q6_K at an identical
  shape), so the discount belongs to the step, not to the encoding.
* **Fixed as part of this phase:** the `token_embd` over-count, in both places it lives
  (`sn-core::budget` and `Tools/roofline.py`, with the `plan-check` gate widened to compare
  `gather_rows`/`row_bytes`): 8,813,935,104 → **8,241,808,128 B/token**, the embedding counted as the
  single 2304 B row it is (§2.1), pinned by `tests/real_model.rs`.
* **Re-scored consequence (the point of the phase):** AWQ's remaining 0.513 GB/token is worth
  **~+1–2 % decode** at the measured payout, not +11 %. Phases B–E are not a throughput purchase at
  that price. The same measurement prices the alternative: the GEMV class runs at ~180 GB/s inside the
  graph against 200–230 standalone and 281 measured for the device, and that gap is ~5–17 ms/token —
  3–10× what the encoding change buys, and a kernel/scheduling question rather than an encoding one.

**B · The bridge (2–4 days).** `sn convert hf` (or `Tools/awq_to_gguf.py`): §1.3 name map, §1.4
metadata, §1.5 vocab, `q4_ag128` encoding, unused classification. `Hyperparams::from_hf_config` +
`Plan::weight_slot` refactor of §4.1 (the GGUF path keeps `tensor_block` as its slot→name rule).
Gate: `sn dump --plan` on the new file is *identical* to the GGUF's 57-execution plan (the existing
`plan_gates.rs` invariants hold); `sn dump --tensors` shows every role with the same element counts
as §2.1's table; `Tools/awq_ref.py` agrees with `sn deq` on ≥ 40 sampled blocks/tensors to the bit;
`sn hip info` loads it and resolves all 13 `MATMUL_ROLES`. — **DONE 2026-11-30, ALL FOUR GATES
PASS.**

Where it lives: the private type in `qtypes`/`dq` (§6's layout, `ty::Q4_AG128 = 60`, 67 B per
128-element block); a GGUF *writer* (`gguf::Writer`, offset-addressed `DataWriter`) and a
safetensors *reader* (`safetensors::Checkpoint`) in `sn-core`; the map, the metadata and the repack
in `sn-core::hf`; the CLI is `sn convert hf --in <dir> --out <file> [--mtp quantize|f32] [--jobs N]
[--dry-run]`; the gates are `Tools/plan-diff.py`, `Tools/awq_ref.py` and `tests/awq_bridge.rs`
(5 tests, 4 of them reading the real checkpoint). Built image:
`Engine/target/phase-b/SenseNova-Loop-9B-AWQ.gguf`.

* **Gate 1, the plan.** `Tools/plan-diff.py` on the two files: 44 metadata keys equal (the whole
  `sensenova_loop.*` set *and* the tokenizer arrays, chat template included — the only differences
  are the file's labels), and the `sn dump --plan` execution table is **57 rows identical**.
  `Hyperparams::from_hf_config` derives every one of them from `config.json` + `mtp/config.json`,
  and `tests/awq_bridge.rs` asserts the two paths build the same `Plan`, execution by execution,
  including `Dims`.
* **Gate 2, the tensor table.** 490 tensors in both files; 29 folded roles with identical element
  counts and identical shapes; 9,200,240,000 elements both. Stored bytes 5,807,658,496 →
  **4,852,323,840 (−16.45 %)**, which `sn dump --plan` turns into **6.941 GB streamed per token**
  against the reference file's 8.242 GB (−15.8 %). §2.1 predicted 6.902 GB: the 0.56 % overage is
  exactly the two things §2.1 counted as 4.156 bpw on disk — the 4.1875 bpw of an *aligned* block
  (§6) and widening `ssm_beta_alpha`/`ssm_conv1d`/norms to f32. Conversion cost: 4.2 s wall on 16
  workers, peak host RSS 2.84 GB (§9's streaming requirement holds — the 5.6 GB checkpoint and the
  4.85 GB image are never both resident), 335 source tensors classified unused with a reason (333
  vision, the unused loop gate, the draft's spare norm).
* **Gate 3, the values.** `Tools/awq_ref.py`: **169 sampled rows across 40 folded roles — 158
  bit-exact against `sn deq`, 11 (the self-quantised draft block) within half a step, 0 failing.**
  The oracle reads `qweight`/`qzeros`/`scales` itself and applies §1.2's equation; `bit-exact` means
  equal 32-bit patterns, which is achievable because `(q − zp) · f16scale` is exact in f32. Two
  sample rows sit either side of the `in_proj_qkv + in_proj_z` seam, which is where a wrong
  transpose would show up. The same equation is checked in Rust (`converted_rows_are_the_checkpoints
  _rows_to_the_bit`) so `cargo test` covers it too.
* **Gate 4, load and resolve.** `sn gpu gemm --model <image> --roles` resolves **13 of 13**
  `MATMUL_ROLES` (20 shape entries including the draft duplicates); `sn hip info --weights` uploads
  the 4,852,323,840 B image in one allocation and leaves **3.515 GB free of 8.573** where the
  Q4_K_M file leaves 2.429 GB — the +1.09 GB of KV headroom §9 asked for. No kernels yet: the
  `q4_ag128` GEMV/GEMM is phase D; only `DType::Q4Ag`, `dtype_of` and `dtype_name` were added.
* **Two conventions the plan did not have (§4's list was incomplete).** The GDN per-head vectors are
  stored differently by the two formats, and reading them wrong is silent: the checkpoint lays
  `A_log`/`dt_bias` out group-major `[n_groups, heads_per_group]` where the engine reads them by
  head, and the reference file stores `ssm_a` as `−exp(A_log)` while the checkpoint stores the log.
  Both were measured against the reference file (same permutation for blocks 0, 1, 2 and 4, and
  `−exp(−2.656) = −0.0702` at index 0 of block 0) and both are applied by the converter
  (`hf::repack_gdn_vector`); `gdn_vectors_arrive_in_the_engines_convention` holds the result to the
  bit for `dt_bias` and to 5e‑16 relative for `ssm_a`.
* **What the file is, and is not, comparable to.** The tensors AWQ leaves alone are byte-identical
  between the two files (`ssm_norm` 128/128, `ssm_conv1d`, `ssm_dt.bias` 32/32 after the reorder),
  so the base weights are the same model. The tensors AWQ *does* touch are re-scaled per channel
  relative to the Q4_K_M file — `blk.0.attn_norm` has NMSE 88 and `blk.0.ffn_up` an 11× std ratio —
  and the scaling does **not** cancel against the adjacent norm, so no tensor of one file may be
  mixed with a tensor of the other, and quality can only be compared end to end (phase E). The CPU
  reference forward runs on the image through the truncated-execution path with finite logits; that
  is a smoke test, not the ≤ 1e‑9 agreement gate of phase E.
* **Not measured, on purpose: throughput.** Decode cannot run on `q4_ag128` until phase D, and after
  phase A the −15.8 % byte figure is not a prediction: at the 0.37 payout that phase measured,
  1.301 GB/token removed is worth roughly −2 to −3 ms of a 62 ms step, not −6 ms. Phase E's ≥ +8 %
  gate needs re-reading in the light of §12A before it can be judged.

**C · Encoding + oracle (2–3 days).** `qtypes` entry, `dq::q4ag_{dequant,dot}`, `Mat` arms,
`supported_by_reference`. Gate: `cargo test -p sn-core` dequant/dot tests + `kernel-check.py`-style
comparison of the scalar oracle against `Tools/awq_ref.py` over every role's representative tensor.
— **DONE 2026-11-30, GATE PASSES.**

The encoding half was already engine code when B closed (the type entry, `q4ag_{scale_zp,dequant,
dot,encode}`, the `Mat::row_bytes`/`dot_row`/`dequant_row` arms, `supported_by_reference`, and
`tests/awq_bridge.rs` covering the fused block dot against a materialised row over 9 roles/rows of
the real image). What phase C added is the other half of that gate: a **device-side scalar oracle**
for the new type, and the wiring that compares it against both of the other two readings of the
same bytes.

* `sn_dq_q4_ag` (`phase5.hip`) — one thread per element, byte loads only, no shared memory, no
  algebraic rearrangement. It is deliberately not one of §7's six kernels and will never be called
  by a forward: it exists so that a disagreement has nowhere to hide. Registered through
  `PHASE5_SPECS`/`Phase5::resolve`, so an image built from a source without it fails to resolve.
* `sn gpu dq --model <image> [--rows N] [--samples <file>]` (`sn-hip::gemm::dq_checks`) walks the
  same representatives `sn gpu gemm` benches (`gemm::model_shapes`), uploads them through
  `gemm::upload_shapes` — i.e. through `dq::device_size` and the offset arithmetic the real weight
  upload uses — dequantises sampled rows on the device, and compares them **bit for bit** with
  `dq::Mat::dequant_row` on the file's own bytes. `--rows` defaults to 6 rows per tensor chosen by
  `sample_rows`, which always includes the first and the last row, because a wrong `row_bytes` is
  invisible at row 0. The roles AWQ leaves unquantised (`ssm_beta_alpha` is f32 in this image) get
  the narrowed version of the same claim — a byte round trip through the device — since there is no
  encoding there to decode. Types the GGUF path uses (Q4_K/Q6_K) report `not covered`: their gate is
  `sn gpu gemm`, and the command says so instead of quietly passing.
* `Tools/awq-kernel-check.py` runs the two halves over one sample list: the engine writes the
  `(tensor, row)` list it read (`--samples`), and `Tools/awq_ref.py --samples-file` re-derives
  exactly those rows from the HF shards. So the claim is a chain — device ≡ `sn-core::dq` ≡ the
  checkpoint — with the engine's own scalar reader as the middle term, which is the shape
  `Tools/kernel-check.py` has had since Phase 4.
* **Measured (RX 7700S, the phase B image).** 20 shape entries, **120 rows / 614 400 values, 0
  mismatched**; `resolved 13 of 13 MATMUL_ROLES`, and all 13 roles covered on both halves — 72
  bit-exact rows and 48 within half a step (the self-quantised draft block, `awq_ref.py`'s existing
  exception) on the checkpoint half. `GATE 12C … PASS`. Widening it (`--rows 24`, 480 rows /
  2 457 600 values) also reports 0 mismatched. The output buffer is zeroed before each launch, so a
  kernel that never ran or wrote nothing fails as loudly as a wrong nibble would — the gate cannot
  pass by doing nothing.
* **What that does and does not buy.** It is a second, independent implementation of the §6 contract
  — nibble order, the f16 scale read through `__half` instead of `f16_to_f32`, the 67-byte block
  step, the row stride — agreeing with the Rust one to the bit on the card's own memory. It says
  nothing about speed, and it deliberately asserts *equality*, not a tolerance: `(q − zp) · f16scale`
  is exact in f32, so a differing 32-bit pattern is a defect. A phase D GEMV can now fail for one
  reason only: its own arithmetic or its own scheduling.
* **The alignment note phase D inherits.** A `q4_ag128` super-block is 67 B, so block *b* starts at
  67·b and no block after the first is even 2-byte aligned — unlike Q6_K, whose 210 B super-blocks
  are repacked to a 224 B device stride precisely so that vector loads land. `dq_checks` asserts
  `dq::device_size(t) == t.size` for the type (no repack today, pinned in Rust by
  `dq::q4_ag128_needs_no_device_repack_where_q6_k_does`, which sits next to the code that makes the
  Q6_K case real), and the scalar kernel reads bytes so it is unaffected. Phase D has to choose:
  pad to 80 B (+19 % of the bytes, which gives most of §2.1's win back) or keep 67 B and handle
  unaligned fields explicitly. That is a decision to make with a measurement, not in this phase.
  * **→ answered in §12D: neither option.** The device layout *planes* each row into a nibble array
    and a header array, which costs no bytes and leaves every load aligned; `device_size`, the plan
    model and every byte figure in this document are unchanged by it. The `q4_ag128_needs_no_device_
    repack_…` test this phase added was renamed in D to say what is now true: no *growth*, but a
    repack, and the permutation's field placement is pinned byte for byte.
* **Tests.** `crates/sn-hip/tests/awq_encoding.rs` (the device half, skip-if-no-device/image, and
  the `sample_rows` contract); `sn-core` gains the no-repack/row-stride test; the dequant/dot/encode
  unit tests and the bridge tests from B still pass. `cargo test --workspace` green, `cargo clippy
  --workspace --all-targets` clean.

**D · Kernels (4–6 days).** The six kernels of §7 + registration + `model_shapes`/`dtype_of`.
Gate: `sn gpu gemm --rows 1,2,4,8` and `sn bench gemm --verify-sweep` report ≥ 150 checks with **0
failing** on the new type, and the new type's GEMV lands within 5 % of the Q4_K GEMV's achieved
GB/s (below that, the encoding is not the win the table predicts). — **DONE 2026-11-30. The
throughput gate passes by a wide margin and every new kernel is gated at 0 failing; the check count
is 138, not 150, and §12D explains what the 138 are.**

* **Where it lives.** `phase5.hip`: `sn_q4ag_row_dot_n<T>` (the one implementation of the format, in
  the `sn_q4k_row_dot_n` shape — weight side loaded once, activation side per token, `acc[0..T]`
  returned unreduced for `sn_row_group_sum`) behind `sn_gemv_q4_ag`, `sn_gemv_q4_ag_pair`,
  `sn_gemv_q4_ag_rows`, and `sn_w1_q4ag`/`SnLoadQ4Ag` behind `sn_gemm_q4_ag`; `phase6.hip`:
  `sn_row_gather_q4_ag`; `phase8.hip`: `sn_row_gather_q4_ag_rows`. The norm-folded variants are not
  extra kernels: the row dot takes the same `norm_w`/`eps` pair the Q4_K one does, so Phase 7's
  `norm_into_gemv` works for the type and is gated separately (it is, 19 rows).
* **Registration is by the *qtype* name, not the family name**, because that is what the builders
  already derive: `decode::Builder::gemv` and `prefill::gemm` resolve `gemv_{ty}` / `gemv_{ty}_rows`
  / `gemm_{ty}` from the element type read out of the file. So `PHASE5_SPECS` gained
  `gemv_q4_ag128` → `sn_gemv_q4_ag` and siblings, `Phase5::{gemv_for,gemv_pair_for,gemm_for,gemv_rows_for}`
  gained a `Q4Ag` arm, the three `have = matches!(ty…)` lists and the two gather-name sites
  (`decode`, `prefill`, `mtp`) accept `q4_ag128`, and `gemm::pair_checks` takes the pair kernel from
  the pair's own type. A new unit test asserts that every type `qtypes` can name has a
  `gemv/gemv_rows/gemm/gemv_pair` entry and that the four gather names are registered — the
  string-built names are otherwise a silent miss (a pending name inside a built graph reports as a
  plausible wrong forward, never an error).
* **Two check-harness bugs found on the way**, both of the "the gate could not have failed" kind:
  `rows_checks` walked a literal `["q4_k","q6_k","f32"]`, so the first AWQ run reported
  "0 failing" having never launched `sn_gemv_q4_ag_rows` once; and `pair_checks` stopped at the
  first `q4_k` pair, so the pair kernel was never reached either. Both now derive their type list
  from the shape table.
* **The alignment decision (§12C's inheritance) — neither option that §12C listed.** A 67-byte block
  cannot be made vector-aligned without paying: byte loads cost nothing in bytes and cost everything
  in issue slots (this exact mechanism is measured in `Docs/bench.md` §3.2: Q6_K at a 210-byte stride
  ran 102–108 GB/s, and at a 224-byte stride the same shape of kernel ran 222–239); padding the
  *device* stride to 72 B costs +7.5 % of the weight bytes (4.5 bpw, i.e. 7.42 GB/token — the whole
  all-Q4_K number, which is the point of §2.3) and to 80 B costs +19 % (8.24 GB/token, i.e. the
  Q4_K_M file's number). A **permutation costs nothing**: per row, write all the nibble planes first
  and all the headers after —

  ```text
    [ 64·nb bytes: block b's 64 nibble bytes at 64b ]
    [  3·nb bytes: block b's header at 3b = scale:f16 LE, zp:u8 ]
  ```

  `row_bytes` is still `67·nb`, so `dq::device_size` needs no arm, `upload_weights`'s offsets are
  unchanged, and the plan model never hears about it: `sn dump --plan` / `Tools/plan-check.py` still
  report **6,940,721,760 B/token** (unchanged from phase B) with the gather row at 2,144 B, and
  `Tools/plan-diff.py` against the reference GGUF still passes (490/490 tensors, 57 identical
  executions). Alignment falls out of the model's shapes — every `k` is a multiple of 128, so `nb`
  is a multiple of 16 and every row start (2144 / 4288 / 6432 B), nibble plane (2048 / 4096 / 6144 B)
  and header plane (96 / 192 / 288 B) is a multiple of 16. A wavefront then walks **eight whole
  blocks per iteration** (32 lanes × 16 B = 512 B), the same coalesced pattern `sn_gemv_q4_k` uses,
  and reads 24 header bytes redundantly (L1 broadcast). `dq::q4ag_split` is the one place that knows
  the permutation; both uploaders call it, and every kernel — including phase C's `sn_dq_q4_ag`,
  which now reads planes too — reads only that layout. `dq::q4_ag128_is_planed_for_the_device_without_growing_where_q6_k_grows`
  pins it (byte-for-byte field placement + "the multiset of bytes is unchanged"), and the
  `SN_VERIFY_WEIGHTS` prefix check now builds its expected window through `q4ag_split` rather than
  assuming the file's bytes.
* **No fresh byte-load-vs-planed A/B was run, deliberately.** The price of the unaligned variant on
  *this* card through *this* mechanism is already measured (§3.2, the Q6_K 210→224 pair), and the
  planed kernel lands at the read-bandwidth reference, so the counterfactual would have been a
  second implementation of a number the repository already has. What was measured instead is the
  planed kernel at every shape (§12D table below) plus the value throughput it reaches.
* **Gate, correctness — 0 failing everywhere.** `sn gpu gemm --model <image> --rows 1,2,4,8`:
  **138 checks, 0 failing**. Composition: 40 GEMV rows (20 shape entries × plain + norm-folded),
  12 tiled-GEMM rows (the 4 `ffn_down`/`attn_qkv_gate` shapes at T = 8/64/512), 5 synthetic-f32,
  4 pair (2 oracle + 2 *bit-identical to two single launches*), and 80 row-GEMV rows (9 shapes ×
  T = 1,2,4,8 × oracle + *bit-identical to the single-row GEMV*). Every quantised row lands at
  NMSE 1e‑13…1e‑12 — f32 summation order against `dq::Mat`, nothing else. The plan's "≥ 150" was an
  estimate of that same coverage; the real ceiling is the shape table (20 entries = 13 roles + 7
  draft-block duplicates), and the honest number is 138. The two gathers are gated where the other
  gathers are: `sn gpu phase6` **64 checks, 0 failing** (adds `row_gather_q4_ag embd row (planed
  bytes)`) and `sn gpu prefill` **86 checks, 0 failing** (adds `row_gather_q4_ag_rows[0..2]`), with
  the gate at **0** — bit-exact, because `(q − zp) · f16scale` is exact in f32 and the expected
  values come from `dq::q4ag_dequant` on the file's own bytes while the kernel reads the planed ones.
* **Phase C's chain still holds with the repack inside it.** `Tools/awq-kernel-check.py` after the
  layout change: 120 rows / 614,400 values / 13 of 13 roles, **0 failing**, `GATE 12C … PASS` — the
  claim is now device(planed bytes) ≡ `sn-core::dq`(file bytes) ≡ checkpoint, so `q4ag_split` is
  inside the gate rather than trusted by it.
* **The GGUF path is unchanged**: `sn gpu gemm --model SenseNova-Loop-9B-Q4_K_M.gguf --rows 1,2,4,8`
  → **150 checks, 0 failing**, same as before the phase.
* **A defect the row-GEMV gate caught, and its lesson.** The row GEMV and the single-row GEMV
  contain the *same source*, and they disagreed: 2e‑7 relative, at every shape and every `T`, while
  the oracle check for the same rows sat at 1e‑13. The reason is that `norm_w` is a literal
  `nullptr` in the T-row kernel and a run-time argument in the single-row one, so in one
  instantiation the norm factor folds to 1.0 and the compiler contracts
  `bs*sq − bs*bz*sx` into a different sequence of fused operations than in the other. Fixed by
  writing that block term with `__fmul_rn`/`__fadd_rn` so both instantiations are the same sum by
  construction (the 19 `+ norm folded` rows caught my first attempt at the fix applying the factor
  to the *accumulator* instead of the term — NMSE ~1e1). Two things to keep: "same source" is not
  "same arithmetic", and the bit-identity gate is a strictly stronger instrument than the 1e‑4 NMSE
  gate — the latter reported 0 failing for the whole time the defect existed. The Q4_K and Q6_K row
  dots are bit-identical as measured, but nothing in their source guarantees it; they are the next
  candidates for the same treatment.
* **Gate, throughput — the encoding pays, and the decode of it pays more.** Measured on the RX 7700S
  against the phase A all-Q4_K image of the same model in the same session (`target/phase-a/…Q4_K.gguf`,
  read-bandwidth reference 282.1 GB/s in this run, 281.9 in the control's), GEMV GB/s at the pick
  the engine makes, with the sweep's best in brackets:

  | shape | Q4_K | `q4_ag128` | | shape | Q4_K | `q4_ag128` |
  |---|---|---|---|---|---|---|
  | `output` 248320×4096 | 172.2 | **269.8** (270) | | `ffn_down` 4096×12288 | 211.6/218.5 | **306.5/310.3** |
  | `attn_qkv_gate` 12288×4096 | 206.6 | **274.8** | | `attn_q` 8192×4096 | 198.6 | **275.4/284.0** |
  | `ffn_gate`/`ffn_up` | 201.6/203.3 | **280.4/279.3** | | `attn_output` 4096×4096 | 196.2 | 231.2 (260 at wpr=2) |
  | `ssm_out` 4096×4096 | 193.2 | 226.2 (251 at wpr=2) | | `eh_proj` 4096×8192 | 207.2 | **324.9** |
  | `attn_k`/`attn_v` 1024×4096 | 142.1/139.1 | 130.6/129.8 (151/151 at wpr=4) | | | | |

  The gate ("within 5 % of the Q4_K GEMV's achieved GB/s") is met: 9 of the 11 comparable shapes are
  19–62 % above the control at the same pick; the two narrow ones are −5 % at the pick the picker
  makes and +8 % at the sweep's best. Two things that number does **not** mean, said plainly:
  (i) at 26 MB (`ffn_*`, `attn_qkv_gate`, `attn_q`) the tensor is L2-resident on a 32 MB card, so
  those rows are cache bandwidth, not DRAM — the clean DRAM row is `output.weight` (532 MB vs 572 MB):
  **269.8 vs 172.2 GB/s, +57 %**; (ii) the win is not only the 7 % fewer bytes. At the head shape
  the new kernel moves ~516 G weights/s against Q4_K's ~306 G, i.e. the *decode* is ~70 % cheaper
  per value: one f16 scale and one zp byte per 128 values, no 6-bit scale/min unpack, no
  low/high-nibble split. The tool's own gate agrees from the other side: "gemv ≥ 80 % of measured
  read bandwidth on `ffn_down`" passes here (306.5 / 282.1) and fails for the Q4_K control
  (211.6 / 282.1) — with the same L2 caveat.
* **Row GEMVs behave the same as the Q4_K ones**: `sn bench gemm --verify-sweep` cost ratios
  0.65–0.77 for T = 2…8 across the roles (one weight pass serving T token rows), i.e. the Phase 9
  premise carries over to the new encoding. They are not reachable from a real program on this image
  yet — `sn run --draft` on AWQ is phase E.
* **A finding about the picker, deliberately not acted on.** `pick_warps` is calibrated on Q4_K
  super-blocks (`k/256`) and a `16·CUs` wavefront heuristic. On this image it lands at the sweep's
  best for none of the narrow shapes: 8 of 19 entries are 8–18 % below their own best
  (`attn_k`/`attn_v` 131 → 154 at wpr=4; `attn_output`/`ssm_out` 231/226 → 260/251 at wpr=2), while
  the *same* picker on the all-Q4_K control is at the sweep's best for all 19 (`[PASS]`). The best
  geometry follows the encoding, so a fix is a type-aware model of the work per wavefront — and any
  such change moves the GGUF path's launches too, which §13 makes a non-goal. Carried forward as
  phase E / follow-up, with these numbers as its baseline.
* **Tests.** `crates/sn-hip/tests/awq_kernels.rs` (new) is the fast half of this gate inside
  `cargo test`: it resolves `Phase5` (which refuses a registry with no `gemv_q4_ag128`), asks
  `gemv_for/gemv_pair_for/gemm_for/gemv_rows_for` for the type, then runs `gemm_checks` +
  `rows_checks(1,2,4,8)` over the trunk and draft-block copies of one `q4_ag128` role and asserts 0
  failing, that the row checks actually reached the type, and that the norm-folded path ran for every
  shape. Skip-if-no-device/image as in `awq_encoding.rs`. `sn-core`'s layout test moved with the
  rename described above, and `gemm.rs`'s unit tests now assert that every type `qtypes` can name
  has a `gemv` / `gemv_rows` / `gemm` / `gemv_pair` registry entry and that the four gather names
  exist — the name-derivation is a formatted string, and a missing entry is a wrong forward, not an
  error. `cargo test --workspace` green, `cargo clippy --workspace --all-targets` clean.
* **Not in this phase, by design:** end-to-end decode on the image, the re-frozen AWQ corpus, the
  quality comparison, and §9's load-time report (all phase E). `check::gemm_checks`/`dq_checks` and
  the `--verify-sweep` tables are the surface phase D gates; `sn run` on the image has never been
  run.

**E · End-to-end (2–3 days).** `sn run/serve/chat` on the converted file; re-frozen AWQ golden
corpus; quality comparison vs the GGUF path; §9's load-time report; docs (`design-plan.md` §1
"model facts" gets a second column and a corrected §5 roofline, `bench.md` gets the AWQ rows,
`numerics.md` gains the AWQ dequant contract). Gate: the CPU-oracle-vs-GPU agreement on an AWQ
prompt ≤ 1e‑9; decode throughput **≥ +8 % on the same prompt as today's `--bench 30`** (predicted
+11 %, i.e. 62.1 → ~56 ms/step; anything under +8 % means the new GEMV is not reaching the Q4_K
kernel's achieved GB/s, which phase D already gates, or that the byte model is wrong); `sn serve`'s
OpenAI suite `openai-check.py` passes with the AWQ token expectations. — **RAN 2026-11-30. Throughput
and load-time gates PASS with margin; the quality gate FAILS, and the failure is in the checkpoint,
not the engine.** Building the gate found three real bridge defects and fixed them. Full numbers:
`Docs/bench.md` §11.

* **Throughput (the gate): +33.75 %**, not +8 %. `Tools/quant-ab.py` paired 5 rounds, `--reps 150`,
  `Docs/golden/tokens/phase9-prompt.ids`, `--ctx 2048 --draft 0`: median step **62.959 → 47.072 ms**
  (every one of the 5 rounds negative, −14.5…−18.4 ms). The byte model predicted −6.05 ms at 215 GB/s
  (measured/predicted 2.61), so the win is again mostly *decode cost per weight*, exactly what §12D
  measured standalone. The Phase D "the row GEMVs are not reachable from a real program" line is now
  closed: `--draft` runs on the image (`sn run --model <image> --draft 3 --sp-check`).
* **Load-time report (§9), now a feature:** `SN_LOAD_TRACE=1` prints it from `Substrate::upload_weights`
  (`sn run` prints it after its weight line): per element type — tensors, file bytes, device bytes,
  staging+copy ms — plus the slab size and the process's peak RSS (`VmHWM`). The image: 186 q4_ag128
  tensors / 4.480 GiB staged in **1136 ms**, 304 f32 / 41.1 MB in 16 ms, slab **4.519 GiB**, peak RSS
  **4.712 GiB** — i.e. streaming the planing per tensor keeps host memory within 200 MB of the slab,
  which was §9's question. Total open time 4.8 s against the reference file's 6.0 s, and 0.96 GB more
  VRAM left over.
* **Three defects found and fixed, all in `sn-core::hf`, all invisible to every phase-B/C/D gate**
  (they compare the image against the *checkpoint*, and the checkpoint was being read correctly):
  1. **The norm convention.** The reference converter writes `data_torch + 1` for every `*norm.weight`
     except `linear_attn.norm.weight` (`conversion/qwen.py`, `modify_tensors`); the bridge copied the
     checkpoint's value. Measured on the two images: the reference's `blk.3.attn_q_norm.weight` is
     *exactly* `hf + 1`, and `blk.1.ssm_norm.weight` — the excluded one — is exactly `hf`. Now
     `Namer::norm` / `Job::WidenAdd1`, for the trunk, the head and the draft block.
  2. **The GDN V-head order.** The checkpoint stores value heads **grouped by key head**; the GGUF
     (and this engine) reads them **tiled** (`conversion/qwen.py::_reorder_v_heads`). Implemented as
     `v_head_perm` and applied to `ssm_conv1d` (channel rows, `Job::WidenRows`) and to
     `in_proj_qkv`/`in_proj_z` (row permutation inside the AWQ repack) and `in_proj_a`/`in_proj_b`.
     **Verified bit-exactly against the reference file:** `blk.*.ssm_conv1d.weight`, all 24 of them,
     are now byte-identical to it (they were not before; this is the check that pins the rule).
  3. `ssm_a`'s `-exp(A_log)` is now computed in f64 and rounded once (1 ulp in f32 was a 2.4e‑7
     spread against the reference file; 15 of 24 tensors are now identical, the rest differ ≤ 2.4e‑7).
  After these, every f32 tensor of the image is **byte-identical to the reference file's** except the
  trunk `attn_norm` / `post_attention_norm` / `output_norm` / `nextn.shared_head_norm` — see the next
  bullet, which is §11 risk 1 answered.
* **§11 risk 1 ("is the AWQ checkpoint the same base model?") — NO, not for the trunk norms, and not
  only there.** Measured, not inferred: for the norm families above, `reference − (checkpoint + 1)` has
  a *per-layer mean of −0.06 … −2.5* (`attn_norm`) and `+0.77 … −1.35` (`post_attention_norm`) with an
  sd ~0.2 — for `blk.3.attn_norm` the two vectors are uncorrelated (R² = 0.006). The quantised matmuls
  have the same *structure* but different *scale*: dequantising the same role/row from both files gives
  correlation 0.98–0.995 but RMS ratios of 0.37× (`attn_q`) to 8× (`ffn_gate`). So the two checkpoints
  are different weight sets with per-tensor folds applied in different places — not an encoding
  difference, and not something the bridge can repair.
* **The consequence, measured (the quality gate): the AWQ image is not a usable model yet.** New tool
  `sn score` (`sn-core::score`, pure + unit-tested; one logits read-back per position, deliberately
  outside the graph) scores a text under a model and diffs two runs by prompt/position. Over 1 378
  positions of a new corpus (`Docs/golden-awq/score/*`, prose/code/CJK plus the five golden prompts,
  tokenised by the Phase 10.1 tokenizer): perplexity **9.77 → 2 186 695**, top-1 agreement **0/1 378**,
  top-16 overlap 0.1 %. Greedy output is incoherent ("…demutakan窮…", and `"1, 2, …, 24"` does not
  continue with `25`). A hybrid image — this bridge's AWQ weights with the reference file's trunk norms
  patched in — is *also* incoherent, which is how the norms stopped being the prime suspect.
* **So the gates read:** throughput ≥ +8 % → **PASS (+33.75 %)**; CPU-oracle-vs-GPU ≤ 1e‑9 → **met on
  the phase-B image (6.4e‑12), 3.8e‑7 on the phase-E image** (same prompt, `--ref-tokens 5`; the two
  images differ only in the f32 tensors fixed above, so this is a numeric-amplification question in the
  f16 intermediates, open); `openai-check.py` on the AWQ image → **not run to a pass** (a model that
  emits uniform garbage makes the row meaningless; the suite's token expectations would have to be
  re-frozen from a model that works). The "re-frozen AWQ golden corpus" therefore stays unbuilt: freezing
  a token sequence the model does not produce would be freezing an artifact, not a gate.
* **Open, in priority order.** (1) Find where the per-tensor folds live in this checkpoint — the
  strongest lead is that the AWQ export folded norm/branch scales into the norms and the matmuls
  (measured: norm differences with per-layer means and sd ∝ mean; matmul RMS ratios 0.37×–8× at
  correlation 0.99). Until that is understood, `q4_ag128` stays a *supported encoding*, not a running
  model. (2) The `out_proj` **k-axis** V-group reorder (`Gdn::VCols`) is implemented from the same
  rule but is **not gated**: the reference file keeps that tensor as q4_k, so there are no bytes to
  compare, and the row-equality test cannot state its expectation for a square AWQ tensor
  (`qweight [4096, 512]`, where `k/8 == n/8`) — recorded at the case it was removed from.
  (3) `pick_warps` following the encoding (§12D's finding) is untouched; at 47 ms/step the AWQ path is
  33 % faster with the *current* picker. (4) `sn-core::score`'s `--against` path is the tool for
  re-running the quality comparison whenever the checkpoint question moves.

**F.0 · Ran 2026-12-01.** Two instruments, both in `sn-core::splice` and both unit-tested —
`sn convert splice --base A --other B --roles '<glob>'` (take named roles from another GGUF, every
other byte and all metadata from the base) and `sn convert requant --base A --roles …` (dequantise
named roles and encode them again as `q4_ag128`, reporting the encoder's own worst-block error). They
exist to answer one question: **is the §12E quality failure my bridge, my encoding, or the
checkpoint's weights?** It is the checkpoint's weights. Measured, with the controls first:

* **Controls (the instrument is sound and discriminating).** A `splice` of the reference file with
  nothing matched reproduces it exactly: Δ mean CE **+0.0000**, top-1 **1378/1378**. Splicing
  *byte-identical* tensors — all 24 `ssm_conv1d`, all 96 `hc_*_fn` — changes nothing either
  (100 %, identical to the last bit). So the GGUF writer, the alignment rules, the metadata copy and
  the whole measurement path are clean, and a null effect really means "same bytes".
* **The model is *not* hypersensitive to quantisation noise.** `requant` of all 33 FFN matrices of the
  working file (our own min-max 4-bit encoder, worst block error 2.97e‑2 — nominal): perplexity
  **9.771 → 10.331**, top-1 agreement 86.7 %. Three of them: 9.781, 98.0 %.
* **The same roles taken from the AWQ checkpoint are catastrophic**: one matrix (`blk.0.ffn_down`)
  12.08; three (`blk.0.ffn_*`) **34 232**; all FFN **1 968 400**. And every other family on its own
  lands at 10⁶–4·10⁶ (attention 3.8M, GDN 0.59M, embeddings+`output` 2.39M, trunk norms 1.15M).
  A known-nominal 4-bit error costs 5 % of perplexity; the AWQ values cost a factor 200 000.
* **Why: per-tensor magnitude differences, not noise.** `sn deq` of `blk.0.ffn_down` (no perms, no
  norms, no head order — the simplest role in the model), rows 0 and 2000: RMS(ref) 0.01145 /
  0.01120, RMS(AWQ) 0.00768 / 0.00755 → **ratio 0.67**, correlation **0.989**, relative difference
  **0.35**. Same for other roles at 0.37×–8×. That is a folded scale factor plus a ~14 % residual —
  two different quantisations of one model would differ by ~14 % *with ratio 1.0*.
* **The norms: two conventions, and `post_attention_norm` is not the `+1` family.** With the f32
  tensors read directly (`awq/*` stores norms as **f32**, not bf16 — a detail the research text
  missed): reference `blk.0/3.post_attention_norm` = **−**`post_attention_layernorm` to 0.4 % / 0.7 %
  (checkpoint values ≈ −0.897, reference ≈ +0.894); `attn_q_norm` = `checkpoint + 1` to **0.00000**;
  `attn_norm` = `+1` exactly at L0 (residual 0.4 %) but with per-layer scale factors elsewhere
  (best-fit 0.48 / 0.76 / 0.92 at L3/L7/L20, correlation 0.99); `output_norm` = `+1` to 1.6 %.
  `norm_job` now encodes the two conventions, with `SN_NORM_RULE=verbatim|negate` as an experiment
  switch. **None of the three conventions fixes the model**: reference-style (`+1` / negate by family)
  2.41·10⁶, **verbatim** (what LightLLM's `sensenova_loop` does — `norm_weight.py` `copy_`s the tensor
  and `mhc/pre_norm.py` multiplies by it directly, no shift, no sign flip) **7.04·10⁵** — measurably
  the least wrong of the three, still catastrophic. One family of the pairing is now read the
  reference's way; the rest of the discrepancy is not norms.
* **Pairs are the unit — a real effect, later re-read (see the next two bullets).** Taking the AWQ FFN
  *alone* is 34 232;
  taking the AWQ FFN **with** its `post_attention_norm` is **16.7** (65.5 % top-1). The checkpoint's
  branch weights and its branch norm are self-consistent; it is the mixing with the reference file's
  half of the pair that breaks. The GDN triple (`attn_qkv_gate` + `attn_output` + `attn_norm`) is
  still 988 402, which was read as expected — the GDN branch's other inputs (`ssm_norm`, `attn_q_norm`,
  `attn_k_norm`, conv, `in_proj_a/b`) were left from the other file, and those last three are
  **byte-identical between the two files**, which is itself evidence the AWQ export did not fold a
  factor into the GDN branch input the way it did into the FFN branch. (Re-read below: the FFN
  numbers are a 8–13× branch scale, so 16.7 was a partial cancellation, not evidence of a fold that a
  runtime could undo.)
* **The configs, read in full** (`config.json`, `loop_config.json`, `generation_config.json`,
  `mtp/config.json`). They *confirm* the encoding contract — `quantization_config`: `awq`, 4 bits,
  `group_size 128`, `zero_point true`, `version gemm`, `lm_head: true`, and an `embedding` block
  (`bits 4, group_size 128, layout row_major`) which is exactly the second packing §1.2b found — and
  they confirm the shapes the bridge assumes (`linear_num_value_heads 32` vs `linear_num_key_heads 16`
  = the `per = 2` of `v_head_perm`; `full_attention_interval 4` and `layer_types` say which blocks are
  GDN and which are attention; `modules_to_not_convert` matches what is on disk). `loop_config.json`
  is byte-for-byte the `loop_settings` block of `config.json`. **Nothing in any config describes a
  norm-sign or fold convention**, and no per-layer α vector is stored in the checkpoint — so if the
  AWQ export smoothed, its factors are only recoverable by solving for them.
* **The fold hypothesis is dead — measured, not assumed.** Per-tensor factors (`sn deq`, two rows per
  tensor, the ratio is consistent within a tensor): `ffn_down` **0.67×**, `ffn_gate` **8.0×**,
  `ffn_up` **11–13×**, all at correlation 0.99. For a norm↔branch fold the paired norm would have to
  carry the reciprocal — `post_attention_norm` carries **−1.0** (reference = −checkpoint, measured to
  0.4 %). A branch scaled 8–13× against a norm of unchanged magnitude is not a self-consistent
  re-parameterisation of the GGUF; it is a differently scaled weight set. §11 risk 1 is therefore
  **closed as "different artifacts"**: the operator's judgement (same author, separate Hugging Face
  repos) and the measurements agree. The bridge keeps the checkpoint-native norm rule (verbatim, as
  LightLLM does); the reference-conversion conventions stay available behind `SN_NORM_RULE=gguf`.
* **What that changes about the gates.** "Quality comparison vs the GGUF path" is **withdrawn as an
  equivalence gate** — comparing two different checkpoints position by position is not a test of the
  engine. It is replaced by a self-contained one: an AWQ image must be coherent on its own terms
  (greedy output well formed, perplexity in a sane band) before an AWQ golden corpus can be frozen
  from it. That gate **does not pass** for this release, and no engine change is expected to make it
  pass; `q4_ag128` stays a supported, bit-faithful, 35 %-faster encoding for a future AWQ release of a
  model we can actually run.
* **Where that leaves the phase.** AWQ as an encoding is done and fast (+35 %, §12E); *this* checkpoint
  is a different parameterisation of the architecture and cannot be adopted by mixing files. The
  cheapest remaining hypothesis, and the next experiment: solve the per-tensor factors —
  `k_T = ⟨ref_T, awq_T⟩ / ⟨awq_T, awq_T⟩` per tensor, check `k` is a single number per tensor and that
  `k_norm · k_branch ≈ 1` for each branch — and if it is, add a `rescale` job to the bridge and the
  AWQ path becomes usable. If `k` is not consistent per tensor, the AWQ release simply is not this
  model at the precision we can see, and the honest outcome is: keep GGUF, keep `q4_ag128` supported
  for future AWQ releases, and record the finding.

**F · Native safetensors loading — `sn run --model <hf-dir>`, no image (2–3 days).** §5's S2, promoted
from "optional one-liner" to a phase, because the bridge (B–E) now exists and S2 is what makes the
encoding useful to an operator rather than a build step. Scope, gates and the honest limits:

* **What it removes.** The 4,852,323,840-byte intermediate (`Engine/target/phase-*/…-AWQ.gguf`), the
  `sn convert` step, and the risk of running a stale image against a changed checkpoint. The engine
  reads `model.safetensors.index.json` + `config.json` + `tokenizer.json` and builds the same device
  slab. Disk: **−4.85 GB per model**. Conversion time is not measured (no timer around `sn convert`);
  phase E's load trace says the upload itself is 1.15 s, and F's load-trace gate (item 4) is where the
  read+repack-from-shards cost gets a number.
* **What it does NOT change, and this is the important line.** Everything `sn convert hf` does after
  reading a tensor stays: `hf::Namer::manifest()` (role → `Job`), the norm `+1`, `v_head_perm`, the
  row/`kblk` permutations inside `repack_awq_gemm`, `q4ag_split`, the metadata synthesis. So **F is
  orthogonal to the §12E blocker** — the two paths would produce the same wrong numbers, because they
  consume the same weight *values*. F must not be sold as the fix for "the AWQ checkpoint is not the
  reference model"; §12E's f32/per-role bisection is that fix. What F *does* retire is the small class
  of defects that live in the *file* — metadata keys, tensor tables, dtype tags, offsets — and those are
  already gated by `plan-diff.py` and `--verify-sweep`, so the expected finding is "nothing".
* **What already exists (this is why it is 2–3 days, not a rewrite).** `safetensors::Checkpoint`
  already opens shards by index and reads **one tensor at a time** (`open`, `info`, `read_into`, `read`,
  308 lines); `hf::Namer::manifest() -> Vec<Spec>` is the whole role table with its `Job`s; `hf::convert`
  is the only caller of both, and writing the file is a thin tail of it. `§3`'s table is still the
  inventory of what has to move behind a seam.
* **The seams to introduce (ordered by how much they cost).**
  1. `sn-core::model::Source` — a small trait (`tensors() -> &[TensorInfo]`, `tensor_bytes(role)`,
     `kv()`, `vocab()`), implemented by `gguf::Gguf` (unchanged) and a new `hf::HfDir`. §5 said this
     from the start: keep GGUF as *one implementation* rather than repainting `sn-cli`.
  2. **`Plan::weight_slot(il)`** — §4.1, still the only real model change. `Exec::tensor_block` is
     GGUF's storage convention (`blk.52…55` for physical 28…31); the checkpoint stores each physical
     layer once under `layers.{P}`. Resolve names from `Exec::physical` through a per-source rule, and
     make `tensor_block` a property of the *image* source only. Everything name-built in
     `sn-hip::{driver,decode,prefill,check}` goes through this.
  3. `Hyperparams::from_hf(config.json, generation_config.json)` reusing `hf::read_configs`, plus
     `budget::build` accepting a source whose tensor list comes from the role table (and *reporting*
     the tensors it ignores — `model.visual.*` 0.912 GB, `mtp/*` when `--draft 0` — instead of the
     GGUF rule "unattributed tensor ⇒ error").
  4. `Vocab::from_hf_dir` fed by the existing `hf::read_token_tables` (measured byte-identical to the
     GGUF's tables and `chat_template.jinja`), so this is plumbing, not parsing.
  5. `sn-hip::Substrate::upload_weights` gains an `HfDir` branch: `read_into` → `Job` → one
     `hipMemcpy`, with the `std::thread` pool over tensors. §5's memory constraint still holds and the
     shape is already right: nothing bulk-copies, the largest single host buffer is `token_embd` /
     `lm_head` at ~0.53 GB of encoded bytes, and phase E measured peak RSS **4.712 GiB against a
     4.519 GiB slab** for the image path — an mmap'd shard set has the same profile.
  6. `SN_VERIFY_WEIGHTS` cannot mean "device bytes == file bytes" for a source that widens (f32 norms,
     `WidenRows`, `q4ag_split`); re-target it at the `dq::` oracle's values for those roles and keep
     byte-identity where the bytes really are the file's.
* **F.0 — the sub-step that *does* serve §12E: `--dequant-f32`.** With a direct source, a `Job`
  variant that dequantises on load (f32 into the slab, no `q4_ag128`, no split planes) costs one arm in
  the repack switch. That puts the *encoding* entirely outside the experiment — 24 GB of f32 weights
  won't fit this card, so scope it per-role (`--dequant-f32 attn_q,ffn_gate,…`), which is exactly the
  knob §12E's follow-up #1 needs for its per-role bisection. Do this first; it is a few hours and it is
  the diagnostic, while the rest of F is convenience.
* **Gates (machine-checkable, in order of cost).**
  1. *Two paths, one result — CPU only, no GPU, runs in `cargo test`.* For the same checkpoint:
     `Hyperparams::from_hf(cfg)` equals `Hyperparams::from_gguf(image)` **field by field**; the tensor
     tables (names, `ne`, `ttype`, byte counts) are set-identical; and for every role the **bytes that
     would be uploaded** digest identically (SHA-256 of the `Job` output on both paths). This is the
     gate that makes the rest of F safe: it says F adds no numeric surface at all.
  2. *Slab digests.* Extend the `SN_VERIFY_WEIGHTS`-style check to compare the device slab per role
     between `--model <dir>` and `--model <image>`: equal digests, not a tolerance.
  3. *Logits.* `sn run --model <dir> --ref-tokens 8` against `--model <image>` on the same prompt →
     NMSE **0**, bit-identical. Stricter than §12E's 1e‑9 on purpose: same bytes, so any difference is
     a loader bug, not rounding.
  4. *Budget and memory.* `--verify-sweep` passes on the dir; peak RSS ≤ the image path + 64 MB;
     `SN_LOAD_TRACE` gains a source column (per shard: bytes read; per role: repack ms) and its totals
     stay within ±5 % of the image path's.
  5. *Nothing moved.* `sn gpu gemm --rows 1,2,4,8`, `sn gpu prefill`, `sn gpu phase6` pass against
     `--model <dir>`; `quant-ab.py <image> <dir>` reports |Δ| < 1 %; `openai-check.py` against
     `sn serve --model <dir>` gives the same answers as against the image. The GGUF path stays
     byte-for-byte as today (§13 non-goal).
* **Deliberate non-goals for F.** No on-device repack (the host loop is measured to keep the copy
  pipe busy); no reading `model.visual.*`; no bf16 compute; no download/stream-from-Hub; no GGUF
  re-reading of the image (it stays a debug artifact — and `sn convert` stays, because F.1's image is
  what `--ref-tokens`/golden gates in this plan compare against).

**G. Ground truth: the bf16 source checkpoint (ran 2026-12-01).** §11 risk 1 and §12E/F could only
compare artifacts to each other, which cannot separate "the AWQ release is not this model" from "our
bridge reads this model the wrong way". The bf16 checkpoint the releases claim to derive from is now
on disk (`/home/justin/Documents/AI/Models/SenseLoop/orig`, 872 tensors, 18 GiB, all BF16) and it
answers the question outright. It is never run and never fully resident: `Tools/orig-audit.py` walks
one module's *output rows* at a time (default 512 rows = 25 MB per side, read straight out of the
shards), so the audit peaks at ~1 GB RSS on this 15 GiB box with an 8 GiB GPU — the constraint that
made the download look unusable for 3 days was only a constraint on *running* it.

* **The statistic: lattice fit.** Every 4-bit format in play is a 16-code affine lattice inside a
  group — AWQ group 128 with a zero point, GGML Q4_K 16 codes per 32 elements, Q6_K 64 codes per 16 —
  so the grid's own step is known exactly (AWQ: the stored `scales`; Q4_K/Q6_K: `d * scale_j`) and a
  faithful encoding must sit within **half a step** of it. A different checkpoint has no reason to lie
  on the grid, so `frac ≤ 0.5 step` needs no tolerance and no scale choice. Because a diagonal rescale
  is exactly what an AWQ fold is, the verdict is taken *after* the optimal diagonal: the post-fit
  correlation is reported in closed form on both axes (`Σ⟨o,a⟩²/⟨a,a⟩ ÷ ⟨o,o⟩`), which is what a fold
  — per input channel or per output channel — cannot beat.
* **Measured** (`--mode weights`, layers 0 and 20, `mlp.gate_proj` / `mlp.down_proj`; the `floor`
  column is a min-max 4-bit quantisation of the truth on the same grid, i.e. what "faithful" scores):

  | artifact vs bf16 truth | corr | post-fit corr (col / row) | ≤ 0.5 step | ≤ 1 step | floor ≤ 0.5 |
  |---|---|---|---|---|---|
  | `SenseNova-Loop-9B-Q4_K_M.gguf` | 0.9974 – 0.9998 | 0.9974 / 0.9974 | **99.5 – 99.7 %** | 100 % | 99.9 % |
  | `SenseNova-Loop-9B-AWQ` | 0.235 – 0.243 | 0.243 / 0.495 | **13 – 18 %** | 29 – 34 % | 99.9 % |

  Against each other the two artifacts also correlate at 0.24, so the 0.98 – 0.995 same-role figure
  quoted in §12E does not reproduce at whole-tensor scale (it was sampled rows). The GGUF path's
  quality is now measured against the *checkpoint*, not against a reference file: the Q4_K_M release
  sits on the 4-bit floor.
* **It is not our decode.** The packing is the only reading of these tensors that carries any signal:
  a sweep of alternative k-axis layouts scores +0.2518 for the layout we use against ≤ 0.005 for
  intra-group transposes, reversals, global strides and the random control, the nibble→output-channel
  map is diagonal (cross terms 0.000), and the group axis is forced by the tensor shapes
  (`scales [k/128, n]`, `qweight [k, n/8]`). `sn deq` and `Tools/awq_ref.py` agreeing bit-for-bit —
  the §12B gate — only ever proved the two decoders agree with each other; this is the first
  comparison against the source, and it is the one that can find a shared wrong assumption. Two tool
  bugs surfaced on the way and are fixed in the audit: `np.memmap(dtype=…, offset=bytes)` **truncates
  the offset to a multiple of the item size**, and a safetensors header is `8 + len(json)` bytes — not
  a multiple of 4 — so every tensor after the first in a shard decoded from the wrong bytes; and a
  `if slots.get(layer)` test that was falsy for `blk.0`.
* **Where the AWQ release *does* come from this checkpoint.** Census over every tensor the two
  releases share unquantised: **byte-identical** to the source — `linear_attn.A_log`, `dt_bias`,
  `conv1d.weight`, `linear_attn.norm`, `mhc_attn.{weight,bias}`, `mhc_ffn.{weight,bias}`,
  `self_attn.q_norm`, `self_attn.k_norm`, `loop_gate.logits`, and the whole `model.visual.*` tower.
  Different, by systematic scalar factors: `in_proj_a`/`in_proj_b` ×0.5135 (corr 0.985),
  `input_layernorm` ×7.67 (corr 0.78), `post_attention_layernorm` ×5.73 (corr 0.94),
  `model.language_model.norm` ×1.11 (corr 0.99). Frozen side parameters survived and everything a
  quantiser touches or an α-fold rewrites did not — the shape of an export that quantised the wrong
  weights, not of a re-parameterised model.
* **Consequences.**
  1. §11 risk 1 is closed with a measurement, not an inference: the AWQ tensors are not a quantisation
     of this checkpoint (residual 2.4 lattice steps after the most generous diagonal fit, where the
     bound for a faithful encoding is 0.5). No convention, permutation or bridge change recovers them.
     `q4_ag128` stays a supported encoding; this release stays an unusable model.
  2. **The norm conventions are corrected, and a real bug went with them.** Over all 33 blocks,
     `image = checkpoint + 1` with **zero** residual for `attn_norm`, `post_attention_norm`,
     `attn_q_norm`, `attn_k_norm` and `output_norm`, and `image = checkpoint` exactly for `ssm_norm`.
     §12F's `post_attention_norm = −checkpoint` was an artifact of measuring against the AWQ file —
     which is not the source. `hf::norm_job` no longer emits `WidenNegate`; `SN_NORM_RULE=gguf` now
     means exactly "`+1` on every norm except `ssm_norm`", matching the fork's `conversion/qwen.py`.
     The AWQ-release-native default stays verbatim (its own runtime does a bare `copy_`), which is
     still the right default for a file whose norms cannot be traced to any source.
  3. Two reference-GGUF layout facts, now measured rather than assumed: `ssm_a` is `exp(A_log)`
     (`hf.rs` already writes that), and `ssm_dt.bias` is head-interleaved — the gguf's first four
     values are the checkpoint's indices 0, 2, 4, 6. `ssm_out` is the one role whose rows do *not*
     compare to the source (corr 0.06) because its k axis is tiled-V-head reordered (§4.2); that role
     stays gated through `awq_ref`'s V-region rows.
  4. **The cheap path to a usable quantisation is ours to build:** convert the bf16 source with our
     own encoder and gate it tensor-by-tensor against the source (F.0's `--dequant-f32` plus
     `orig-audit`), instead of waiting for a corrected AWQ. `orig-audit --mode weights` is now the
     quantisation gate that needs no reference file, no corpus and no GPU. **This is what happened**,
     and it is written up in `Docs/custom-quant-plan.md`: the source-native `q4_ag128` image builds,
     scores 100 % within half a lattice step there, and is +33.83 % t/s — but costs 1.09 ppl at
     4.19 bpw, so it did not become the default (`Docs/bench.md` §13). The `q4_ag128` encoding stays,
     the AWQ bridge does not ship.


---

## 13. Explicit non-goals

Vision tower (the 0.912 GB of `model.visual.*`); producing our own AWQ quantization of an unquantized
checkpoint (except the MTP self-quant of §10); GPTQ/Marlin/`g_idx`-style variants; n-major AWQ
kernels (§5); online/dynamic quantization; changing the GGUF path's behaviour, gates, or golden data.

---

## Appendix A — what the LightLLM fork is (and is not) useful for

`Tools/llama.cpp-awq/LightLLM` is a Python/Triton engine for CUDA. It is **not** a kernel reference:
its AWQ path (`lightllm/common/quantization/awq.py`) delegates the actual math to vLLM's CUDA ops
(`awq_gemm`, `awq_dequantize`, `awq_marlin_repack`, `apply_awq_marlin_linear`) and picks between them
by a batch-size heuristic (`NEED_DEQUANT_WEIGHT = numel >= 256`). None of that builds on ROCm.

It *is* a useful second opinion on semantics, all of which agrees with this document:

* `sensenova_loop/config.py::get_loop_layer_indices` builds the 56-visit execution list from
  `loop_settings.{start,end,eval_count}` — the same expansion `Plan::build` derives from
  `loop.count`, and `_init_weights` allocating `num_physical_layers` weights and aliasing
  `trans_layers_weight` confirms the checkpoint stores each physical layer once (§4.1).
* `qwen3_5/layer_weights/transformer_layer_weight.py` loads `in_proj_a/in_proj_b` as plain BF16
  when they appear in `modules_to_not_convert` (HEAD commit "load mixed-precision AWQ checkpoints")
  — §4.3; and `_split_linear_in_proj_qkv` splits `in_proj_qkv` along `n` with `pack_factor = 8`
  for `qweight`/`qzeros` and 1 for `scales` — the packing of §1.2.
* `awq.py::_create_weight` allocates `qweight [k, n/8]`, `scales [k/g, n]`, `qzeros [k/g, n/8]`,
  confirming the `gemm` layout, and its `pack_factor = 8` matches the measured nibble order.
* `normalize_model_config` shows how the HF config maps onto engine fields (rope_parameters →
  rope_scaling, `text_config` flattening) — the same derivation table as §1.4.

Useful as documentation only; nothing in it can be linked, run, or copied here.
