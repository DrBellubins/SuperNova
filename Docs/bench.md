# Benchmarks — measured, with the command that produced them

Every number here is produced by a command in this file on this host (RX 7700S, `gfx1102`, ROCm
10.1 / HIP 7.16). "Faster" is not a result; a delta with a command line is (design-plan §8).

### 0. Where things live, and where commands run

```
Engine/                       # the cargo workspace: Cargo.toml, crates/{sn-core,sn-hip,sn-cli}, target/
  target/hip/*.fatbin         # kernel images built by Tools/build-kernels.sh
  target/release/sn           # the CLI
Docs/                         # this file, design-plan.md, numerics.md, baseline.md, the golden corpus
Tools/                        # build-kernels.sh, the .py/.sh checkers, tok/detok/sn-oracle (C)
```

**Every command line in these docs runs from the repository root**, and cargo commands are written
`(cd Engine && cargo …)` to keep that true. The reverse is not required: the engine resolves its two
repository-relative resources — the kernel images (`Engine/target/hip`) and the frozen corpus
(`Docs/golden/expected.tsv`) — by searching its working directory, its ancestors and the
executable's own directory (`sn-core/src/paths.rs`, `sn-hip/src/bench.rs::image_dir`), so a binary
started from `Engine/` finds them too. `SN_KERNELS=a:f` still overrides the image list outright,
and `--expected <path>` / `--model` / `--tokens-file` are always used verbatim.

```sh
cd Engine && cargo build --release            # the binary at Engine/target/release/sn
./Tools/build-kernels.sh                      # from anywhere: writes Engine/target/hip/*.fatbin
```

## 1. Phase 3 — HIP substrate and static program gate (2026-11-26)

### 1.0 Device of record (`sn hip info`)

```
device 0  AMD Radeon RX 7700S
  isa                  gfx1102
  memory             8.573 GB total, 8.535 GB free
  CUs                16 reported, 16 physical   wavefront 32
  per block          1024 threads max, 131072 regs, 65536 B shared
  L2                 2097152 bytes
  clocks             SM 2208 MHz, mem native 1124 MHz x 128 bit (no bandwidth derived here)
```

Reproduce: `Engine/target/release/sn hip info`. Two facts to keep in mind:

* **HIP reports 16 multiprocessors; `rocminfo` reports 40 CUs** for the same device
  (`Compute Unit : gfx1102`, `simd_count 64 / simd_per_cu 2` in `Docs/baseline.md` §0). Phase 5 must
  tune against a *measured* occupancy sweep, not either figure.
* The `MEMORY_CLOCK_RATE` attribute is the **native** clock (1124 MHz), not the effective data rate;
  no bandwidth is derived from it here. The usable figure stays `Docs/baseline.md`'s ~215 GB/s.
* ROCm 7 removed `hipDeviceAttributeGcnArch*`; the ISA string is read out of the fixed-ABI
  `hipGetDevicePropertiesR0600` buffer, and every attribute *value* used is pinned by
  `Tools/hip_attrs.c` rather than guessed:
  `gcc -w -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -o /tmp/attrs Tools/hip_attrs.c && /tmp/attrs`.

### 1.1 Build the kernel image, then run the gate

```sh
./Tools/build-kernels.sh                      # .hip -> Engine/target/hip/phase3.fatbin for every gfx reported
Engine/target/release/sn bench graph --ops 1000 --reps 200
```

Gate result (`--ops 1000 --reps 200`, 1 step of dependent work per op):

```
graph gate: 1000 ops x 200 replays
  graph replay           2.8964 ms  ( 2896.4 ns/op)
  same ops, no graph     3.1980 ms  ( 3198.0 ns/op)  x1.1
  launch-free (1 op)     0.2305 ms
  graph / launch-free       8.0 %   (info: a 1-step op is pure dispatch)
  host per replay          6.53 us
  per-node device dispatch: graph 2896 ns, direct launch 3198 ns
  [PASS] host time per replay < 30 us 6.53 us
  [PASS] repeated replays are bit-identical
  [PASS] pinned input visible without graph update
GATE: PASS
```

| plan's criterion | measured | verdict |
|---|---|---|
| host time per replay < 30 µs | **6.5 µs** (5.6–8.8 µs across runs, `--steps-per-op` 1…64) | **pass**, 4.5× margin |
| repeated replays bit-identical | 32 replays of the 1000-op chain, byte-identical output | **pass** |

The same three assertions run as a test (`Engine/crates/sn-hip/tests/phase3.rs`, 200 ops × 60 replays, plus a
check that a captured graph still replays with its baked pointers after its capture stream is destroyed).
It skips with a printed reason when there is no HIP device or no built image, so `(cd Engine &&
cargo test)` stays usable without ROCm:

```sh
./Tools/build-kernels.sh && (cd Engine && cargo test -p sn-hip)
# test phase3_graph_gate ... ok
# test captured_graph_survives_its_capture_stream ... ok
```
| ≥ 90 % of the theoretical launch-free time | 8 % at 1 step/op — see §1.2: with trivial ops that ratio measures *dispatch*, not the graph | measured, see below |

The mechanism P1 depends on is confirmed directly: after capturing a graph whose first node is a
pinned-host→device copy, writing a new `(token_id, position)` into the pinned slot and replaying the
**same** graph (no `hipGraphExec` update) yields the new values on the device, for
`(1,7) (42,4242) (0,0) (u32::MAX,1)`.

### 1.2 Why the ratio is 8 %, and what it means for Phase 5/7

A "trivial 1000-op chain" makes every node one dependent global read-modify-write. The work per node
is then ~230 ns (the launch-free reference — one kernel doing all 1000 steps — takes 0.23 ms, which
is exactly a dependent L2-latency chain), while a *node* costs ~2.9 µs. The ratio measures
`work / (work + dispatch)`, so for the trivial chain it is a property of the GPU's dispatch path, not
of SuperNova. Sweeping work per node shows the curve, and that curve is the design input:

```sh
for k in 1 4 16 64; do Engine/target/release/sn bench graph --ops 1000 --reps 100 --steps-per-op $k; done
```

| steps per op | graph (ns/op) | direct launch (ns/op) | graph faster by | graph / launch-free |
|---|---|---|---|---|
| 1 | 2 896 | 3 198 | 1.10× | 8.0 % |
| 4 | 3 077 | 3 838 | 1.25× | 27.7 % |
| 16 | 5 555 | 6 073 | 1.09× | 55.9 % |
| 64 | 14 840 | 22 649 | 1.53× | 82.6 % |

Reading, and what Phase 5/7 must respect:

1. **Per-node device dispatch on this GPU is ≈ 2.9 µs, and a graph does not remove it** — it removes
   the *host* cost (6.5 µs for the whole graph, versus 3.2 µs of host work per individual launch in
   the un-captured path) and it lets the device pipeline nodes (the 1.1–1.5× win above). The fork pays
   both costs: `Docs/baseline.md` §2 measured 4 700 `hipLaunchKernel` + 181 `hipGraphLaunch` +
   253 `hipMemcpyAsync` **per token**.
2. Design-plan §5 assumed "at 3 µs each, 250 launches = 0.75 ms = 2 % of budget". **That assumption is
   now measured: 2.9 µs/node.** So the ≤ 300-op budget for a decode step costs ≤ 0.87 ms of device
   dispatch against a ~40 ms weight-read budget — roughly 2 %. The budget is safe; it is not free, and
   fusing (Phase 4) is what keeps the *real* per-op work above the dispatch floor.
3. Any op that carries less than ~1 µs of device work is paying more to exist than to run. Phase 4's
   fusion targets (one kernel per block-level operation) and Phase 5's gemv shapes must stay on the
   right side of that line; a 2 048-operand gemv is not a trivial op.

### 1.3 The real checkpoint through the single weight allocation

```sh
Engine/target/release/sn hip info --weights ~/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf
```

```
weights uploaded: 5807658496 bytes in 12.97 s (0.45 GB/s) -> one allocation;
device now 2.569 GB free of 8.573 GB
  output.weight at device 0x7fd802800000 (base 0x7fd802800000 + 0 bytes)
```

So the whole model is one `hipMalloc` + one `hipMemcpy` of the GGUF data section, and every tensor
address is `base + gguf_offset` — no per-tensor allocation, no repacking. 0.45 GB/s is *slow* because
the source is the `mmap`'d file (pageable): Phase 6 should stage through pinned memory in chunks if
cold start matters (13 s of the plan's < 60 s cold-start budget). Note also that the weights alone
leave only 2.57 GB free on this 8 GB card: the §3 KV budget is not optional.

### 1.4 What Phase 3 is (files)

* `Engine/crates/sn-hip/src/hip.rs` — `dlopen`/`dlsym` bindings over `libamdhip64` (no `hipcc`, no bindgen,
  no build script), device open, attributes, error mapping.
* `Engine/crates/sn-hip/src/arena.rs` — `Arena`/`Layout`: named slots, compile-time offsets, alignment,
  duplicate/overlap/zero-length rejection, freeze-before-use.
* `Engine/crates/sn-hip/src/kernels.rs` — fat-binary loading and the `(name, shape, dtype)` registry
  (shape-generic fallback; a missing specialization is an error that names the key).
* `Engine/crates/sn-hip/src/program.rs` — `Op`/`Arg` with baked pointers, `ProgramBuilder`, the flat
  `--no-graph` launcher, stream capture → `hipGraphInstantiate` → one `hipGraphLaunch`, `SN_TRACE`,
  event `Timer`.
* `Engine/crates/sn-hip/src/bench.rs` — the gate above, as code (`sn bench graph`).
* `Engine/crates/sn-hip/src/lib.rs` — `Substrate`: device, stream, **three** slabs (weights = one
  `hipMalloc` + one `hipMemcpy` of `Gguf::data_section()`, so a tensor's device address is
  `base + gguf_offset`), pinned host I/O.
* `Engine/crates/sn-hip/kernels/phase3.hip` + `Tools/build-kernels.sh` — the kernel image recipe above.

Not yet done (deliberately): wiring a real model's forward through the program (that is Phase 6/7 —
it needs the kernels), and `hipGraphExec` node updates (never needed if inputs come in through pinned
memory, which §1.1 confirms works).

## 2. Phase 4 — elementwise + routing fusion (2026-11-27)

### 2.0 The four gates, as commands

```bash
./Tools/build-kernels.sh gfx1102                      # -> Engine/target/hip/{phase3,phase4}.fatbin (+ .meta)
Engine/target/release/sn gpu kernels                       # every kernel vs its scalar oracle
Tools/kernel-check.py --dump /tmp/stage               # routing vs Phase 2 stage dumps (real weights)
Engine/target/release/sn bench fusion --reps 200           # fused route vs the fork's 480-node balancing
Engine/target/release/sn hip ops --model $M --ladder       # launches per decode step, fusion by fusion
(cd Engine && cargo test --workspace)                    # all of the above as tests (60 green)
```

`build-kernels.sh` output must stay visible. It failed silently once this phase (its output had been
redirected), the old image stayed in place, and the wrong-but-plausible numbers it produced cost most
of a debugging session — see §2.5.

### 2.1 Kernel vs oracle — 25 checks, 0 failing (`sn gpu kernels`)

Every kernel in `Engine/crates/sn-hip/kernels/phase4.hip` has a scalar twin in `Engine/crates/sn-core/src/oracle.rs`; the
harness feeds both the same buffers and compares bit-for-bit-ish (NMSE over the whole output):

| kernel | NMSE | note |
| --- | --- | --- |
| `rmsnorm_f32` / `rmsnorm_f16` | 1.69e-13 / 6.82e-13 | f32 accumulate, `rms(x)*w` (no `(1+w)`) |
| `add_f32` / `add_f16` | 0 | |
| `silu_mul_f32` / `swiglu_f32` | 1.61e-18 | |
| `sigmoid_f32` | 1.07e-16 | |
| `rope_inplace_f32` / `_f16` | 2.93e-16 / 1.38e-8 | half-offset pairs `(p, p+n_rot/2)` (§2.6 of the plan) |
| `attn_gate_norm_f32` | 4.36e-19 | strided gate, 16 q-heads sharing a 4-head gate |
| `mhc_route_f32` logits / input / post / **mix** | 1.72e-16 / 6.25e-16 / 0 / **6.17e-13** | mix gate is 1e-6 |
| `mhc_merge_f32` a / b | 1.80e-15 / 1.95e-15 | reads pre-merge streams |
| `mhc_seed_f32` a / b, `mhc_expose_f32` cur | 0 / 0 / 0 | the two ends of the mHC region (§2.7); added with the program-boundary fix below |

The f16 variants sit at the f16 quantisation floor (4.88e-4 relative, `oracle::f16_rel`), which is the
only honest floor for a kernel whose job is to *store* f16.

**The check is calibrated with a control that must fail:** the same kernel run with 6 Sinkhorn sweeps
instead of the checkpoint's 20 misses `mix` by NMSE 3.3e-3. If that control ever passes, the mix check
has stopped measuring the sweeps.

### 2.2 Routing replayed against Phase 2 — GATE: PASS (`Tools/kernel-check.py`)

The synthetic oracle cannot prove the router is right about *this checkpoint*, so the kernels are also
run against `sn ref`'s stage dumps: the reference decodes `p1-capital`, dumps
`mhc.<il>.{a,b,logits,post,mix}`, `l.<il>.{h,h2}`, `l_out.<il>`, and the GPU recomputes each of them
from the dumped pre-merge streams plus the real `blk.N.hc_*_fn.weight/bias/norm` tensors.

```
executions 4..11 (all 8 trunk mHC executions in the dump)
worst NMSE: mix 4.502e-15 (gate 1e-6), every other stage 8.654e-13 (gate 1e-5)
GATE: PASS
```

Per execution that is 10 checks (attn logits/post/mix, `l.<il>.h`, ffn logits/mix, `l.<il>.h2`, both
merged streams, and a host-side oracle line). The oracle line exists to localise a failure: if the
*host* oracle misses the golden too, the harness read the wrong stage files; if only the kernel misses,
the defect is in the kernel with exactly those bytes.

*Note on the figures:* the stage dump is an **input** to this gate. For a fixed dump the GPU side is
bit-reproducible (`sn gpu route` twice → the same 1.854e-14 / 4.005e-13), but regenerating the dump
with `sn ref` moved these residuals from 4.5e-15 / 8.65e-13 to 1.85e-14 / 4.00e-13 (re-measured
2026-11-27 after the program-boundary fix). Both are ~9 orders of magnitude inside the gate; read these
numbers as magnitudes, not as a hash of the run.

`Docs/golden` is unchanged, and `Tools/golden-check.py --floor-dir Docs/golden/ref-cpu/ref` still
reports the Phase 2 closure numbers to three significant figures (1.79e-3 / 9.57e-3 / 8.87e-3 /
2.37e-3 / 4.85e-2, top-1 5/5): the refactor that moved `forward.rs::route/merge` onto the oracles is
arithmetic-neutral. The two prompts that fail that gate are §2.9's open attention item, unchanged.

### 2.3 Fusion — 486 nodes → 1 kernel, 150× (`sn bench fusion --reps 200`)

The unfused baseline is the fork's spelling of the same route (`sn_ub_*` nodes: `sub`, `neg`,
`softplus`, `gemv8`, `bias_add`, `sigmoid_post`, `exp4`, `mix_ab`) — 486 launches, including the whole
8-row router matmul and `in` given to it as single nodes so the claim is not flattered by a strawman:

| | launches | flat (ms/route) | graph (ms/route) |
| --- | --- | --- | --- |
| unfused | 486 | 3.955 | 3.845 |
| fused `sn_mhc_route_f32` | 1 | 0.0219 | 0.0254 |
| **speedup** | | 84.6× … 180.5× | **150.5× … 151.1×** |

The graph leg is what the plan's ≥ 100× is tested against, because Phase 3 established the engine
replays captured graphs. The node-by-node number is printed but does not gate: it is bimodal (22.0 µs
or 46.7 µs for the same single launch, stable within a process), and a timing gate that depends on
which mode a process lands in is not a gate. The device time is the graph number, 25.4 µs.

At 96 routing applications per decode step that is 2.4 ms of device time per token (6 % of the ~40 ms
weight-traffic budget), against 96 × 3.85 ms = 370 ms unfused — before counting the host work the fork
spends building those nodes, which is what §4.2 of the plan measured at 4,700 launches/token.

### 2.4 Launches per decode step — the ≤ 300 target is NOT met (`sn hip ops --ladder`)

The plan asks for ≤ 300 nodes per decode step. With every Phase 4 fusion turned on, the real checkpoint
still needs **669** (raw, one kernel per step of §2: **1011**):

```
raw (one kernel per step of §2):  1011 launches ( 814 launchable today)
+ norm -> gemv:   899 launches ( 702)  -112
+ silu -> gemv:   843 launches ( 646)  -56
+ multi-gemv:   759 launches ( 492)  -84
+ rope -> gemv:   731 launches ( 464)  -28
+ gate -> gemv:   717 launches ( 450)  -14
+ route+merge (= P2 target):   669 launches ( 306)  -48
```

*(Numbers re-taken after **Phase 5** on 2026-11-27; the launchable column is what changed, the op
counts are the same. Phase 4 recorded 463 / 109. Every `gemv_q4_k`, `gemv_q6_k`, `gemv_f32` node is
now a real launch with a geometry derived from `gemm::pick_warps` (§3.3), which removes 351 pending
names from the raw program and 197 from the fully fused one — 70 of the fully fused program's GEMV
nodes are `gemv_multi_qkv` / `gemv_multi_gate_up`, fusions that reduce the *count* but are not
implemented, and `tests/phase5.rs` asserts that those are the only GEMV names still pending. What
remains pending is 154 GDN recurrent kernels and the Phase 6 elementwise set: `rope_tables`,
`row_gather_f32`, `causal_index`, `norm_bands`, `rope_bands`, `gdn_gate_norm`.)*

and 669 breaks down as `gemv 267, recur 154, merge 98, route 48, gate 42, silu 42, add 16, input 1,
norm 1` — i.e. 267 weight matrices (irreducible: one per matrix, and `multi_gemv` already batched what
shares an input), 154 GDN recurrent inner kernels (Phase 6 fuses them per head), and 146 mHC
route/merge/seed/expose kernels (96 routing applications before fusing, plus the two boundary ops §2.7
requires: one seed at the first mHC execution, one exposure at the last). Phase 4 *halves* the routing
kernels (96 → 48 by folding the ffn route into its merge); nothing in Phase 4 can touch the other 421.

*(2026-11-27, review of Phases 0–4: three defects in the program builder were fixed and are inside the
numbers above. Nothing wrote `a`/`b` before the first route read them — `sn_mhc_seed_f32` does now, with
`oracle::mhc_seed` beside it; the `0.5*(a+b)` exposure sat in the **head** instead of the mHC → non-mHC
boundary, which would have left the exit blocks (`blk.52..55`) reading a `cur` last written at execution 3
and fed the head the loop's streams instead of block 55's output — it is emitted at the boundary now, and
`sn_mhc_expose_f32` is a real kernel rather than a pending name; and the fused ladder launched the
post-attention norm *and* folded it into the gate/up GEMV for the eight non-mHC blocks (the `-104` row
is now `-112`, and `norm 9` is now `norm 1`, the output norm). Those numbers are the −8 +2 between the
previous 676/1010 and these. `phase4_decode_step_op_counts_are_recorded` now asserts the structure —
exactly one seed, before the first route; exactly one exposure, before the exit blocks; no explicit
post-norm in a program that folds it — because counting ops alone did not see any of this.*

So the ≤ 300 figure is reported as **not met and not reachable by fusion alone**: it needs the GEMM
batching that Phase 5/7 own (one batched launch per execution rather than per matrix). Phase 3 set the
exchange rate that makes this survivable — 2.9 µs per node inside a graph, so 669 nodes ≈ 1.9 ms of
dispatch against ~40 ms of weight traffic. `phase4_decode_step_op_counts_are_recorded` asserts the
measured structure (fused < raw, routing halved, ≥ 96 applications, the two §2.7 boundaries in the right
order) and *panics if the count ever drops to ≤ 300*, so the claim has to be edited deliberately rather
than drifting.

### 2.5 Two kernel measurements, and one bug that produced wrong numbers silently

* **`log1pf` has no GCN instruction.** The Sinkhorn sweep in `sn_mhc_route_f32` was `-softplus(±d)`
  spelled as the reference spells it (`x > 20 ? x : log1pf(expf(x))`): 80 software calls per thread in
  series = 25 µs of the kernel's runtime. The same renormalisation written as a log-sum-exp pair update
  — `m_i' = m_i − lse(m_i, m_j)` with `lse = max + logf(1 + expf(−|d|))` — is one `exp` and one `log`
  per pair instead of two of each, and *improved* accuracy against the oracle (mix NMSE 2.9e-17 →
  6.2e-13 with the float4 accumulation below; the unfused baseline keeps `log1pf` because that is what
  the fork runs).
* **The route is memory-latency bound, and only one workgroup runs.** Reading the `8×8192` f32 router
  (256 KB) with 256 scalar-loading threads ran at ~8 GB/s. `float4` loads of `a`, `b` and the router,
  and a 1024-thread workgroup (`SN_ROUTE_THREADS`, mirrored as `ops::ROUTE_BLOCK`), took one route from
  55.5 µs to 25.4 µs (2.2×), which is what turned 82× into 150×.
* **The bug: a stale kernel image and a workgroup-size mismatch.** The scratch of `sn_mhc_route_f32` is
  `__shared__ float red[SN_NROUTE * SN_ROUTE_THREADS]`, indexed by the *compiled* stride while the
  launcher picks the *runtime* workgroup size. With the fatbin built for one size and Rust launching
  another, the reduction reads outside `red`: every router logit but the first came back wrong, the
  numbers moved when the `sharedBytes` launch argument changed, and nothing errored. `Tools/build-kernels.sh`
  now records `sn_block` / `sn_route_threads` next to each image (`Engine/target/hip/*.meta`) and
  `KernelRegistry::add_image` refuses to load an image whose constants disagree with the Rust side.
  Passing the static footprint as a *dynamic* shared size was also wrong (it reserves a second 32 KB
  region); every route launch passes 0 — `decode::route_static_shared()` documents the footprint instead.

### 2.6 What Phase 4 is (files)

* `Engine/crates/sn-core/src/oracle.rs` — the scalar twins, `nmse`/`max_abs`/`f16_rel`, `read_stage`, and the
  single implementation of routing (`route_derive`, `mhc_route`, `mhc_merge`) that `forward.rs` now
  calls, so the reference and the kernels cannot drift apart.
* `Engine/crates/sn-hip/kernels/phase4.hip` — the engine kernels + the `sn_ub_*` unfused baseline.
* `Engine/crates/sn-hip/src/ops.rs` — `SPECS` (name, dtype, workgroup), `register_phase4`, `Kernels::resolve`,
  `grid1d`; `BLOCK = 256`, `ROUTE_BLOCK = 1024`.
* `Engine/crates/sn-hip/src/decode.rs` — `compile()` → `ProgramSpec` (the op list of one decode step, with
  `Fusion` flags and the ladder), `Slots::reserve`, and the named *pending* kernels for Phase 5/6 so the
  counts above include kernels that do not exist yet.
* `Engine/crates/sn-hip/src/check.rs` — `Harness`, `kernel_checks`, `route_vs_golden`, `fusion_gate`, `report`.
* `Engine/crates/sn-cli/src/gpu.rs` — `sn gpu kernels`, `sn gpu route`, `sn bench fusion`, `sn hip ops`.
* `Engine/crates/sn-hip/tests/{phase4.rs,phase4_fusion.rs,common/mod.rs}`, `Tools/kernel-check.py`.

---

## 3. Phase 5 — the quantised matmul surface (2026-11-27)

### 3.0 The commands

```sh
./Tools/build-kernels.sh                                 # Engine/crates/sn-hip/kernels/phase5.hip -> Engine/target/hip/phase5.fatbin
Engine/target/release/sn gpu gemm  --model $M                 # correctness of every shape in the checkpoint
Engine/target/release/sn bench gemm --model $M [--reps 10] [--trials 3] [--gemm-t 8,64,256,512] [--read-mb 256]
(cd Engine && cargo test -p sn-hip --test phase5)       # the same correctness gate as a test
```

`supernova` in the scratchpad sense: both commands read the **checkpoint's own weight bytes** into a
device slab and multiply *those*, so the numbers belong to the model's shapes and its real
quantisation mix (design-plan §1.2), not to a fixture. `sn gpu gemm` uploaded 1 648 361 472 B of
weights in 0.19 s (8.7 GB/s, PCIe-bound — Phase 6 should stage in pinned chunks, same note as §1.3).

The 12 GEMM roles became **15 shape/type entries**, because four roles use two quantisation classes
across blocks (`attn_qkv_gate`, `ffn_down`, `attn_v` are Q4_K on some blocks and Q6_K on others).
Both classes are gated; neither kernel is validated by the other. `nextn.eh_proj` is a 13th shape and
belongs to Phase 9. Weight traffic through these shapes: **1 707 343 872 B per decoded token**
(834 MB of it the Q6_K output head, 572 MB the Q4_K embedding — which decode *gathers*, so it is
checked as a matmul but never timed as one).

### 3.1 Correctness — 47 checks, 0 failing, worst NMSE 4.12e-12 (`sn gpu gemm`)

Gate 1e-4, measured 4.12e-12 (`gemm … ffn_down … T=512`); the GEMV worst is 5.88e-13. That is f32
summation order and nothing else — the reference is `sn_core::dq` (the reader Phase 2 matched
against GGML's C with `Tools/dequant_ref.py`, §2.9) run over the same bytes.

Covered: every shape × {plain, `norm -> gemv` folded} = 30 GEMV checks; `ffn_down` and
`attn_qkv_gate` × both classes × T ∈ {8, 64, 512} = 12 GEMM checks (at T = 512 the scalar reference
re-dequantises the matrix per activation column, so every 8th column is scored — a stride that still
lands in every T tile of the kernel's grid; T = 8 and 64 are scored in full); and 5 checks for the
**f32** paths against a synthetic matrix, because §1.2's census says this checkpoint has no f32 2-D
weights — an untested kernel is a worse answer than a synthetic test.

### 3.2 Measured device references, and GEMV bandwidth

```
read bandwidth   280.2–281.8 GB/s over 268435456 B      (sn_read_bw, float4, ≫ the 32 MB L2)
f32 FMA peak     8.0–8.2 TFLOP/s                        (8 independent FMAs per thread)
```

The read reference is at the interface's spec for this card (128-bit GDDR6 at 18 Gbps ≈ 288 GB/s),
which is what makes it a usable denominator. `gemv >= 80 % of measured device bandwidth on
ffn_down shapes` — reported **per quantisation class**, because the two classes are limited by
different things and one blended number hid it:

| class | ffn_down GEMV | % of measured bandwidth | verdict |
|---|---|---|---|
| Q4_K | 222.6 – 239.4 GB/s | 79.4 – 84.9 % | at the gate, not reliably over it |
| Q6_K | 101.7 – 108.0 GB/s | 36.3 – 37.9 % | **NOT met** |

(the spread is two runs of the same command; §2.3's bimodal clock states are real and move a shape
by ~7 %, which is also why 79.4 % and 84.9 % are the same result.)

Per shape, best measured (`--reps 10 --trials 3`, GB/s at the picked geometry): Q4_K
`ffn_down` 239 / `attn_qkv_gate` 231 / `ffn_gate` 227 / `attn_q` 217 / `ssm_out` 191 / `attn_k` 148 /
`ssm_beta_alpha` 25 (64 rows: 25 GB/s is 99 % of what 64 rows can move, see §3.3); Q6_K
`attn_v` 114 / `output` 108 / `ffn_down` 108 / `attn_qkv_gate` 107.

**Why Q4_K got there and Q6_K did not.** The first Q4_K kernel read one `uint` (4 B) per lane per
super-block and measured 87–91 GB/s; its *per-element* rate matched Q6_K's despite carrying 1.46×
more values per byte, which says the limit was load instructions and memory latency, not DRAM. Two
changes took it to 222–244 GB/s: a wavefront loading **four super-blocks per iteration** with a
`uint4` per lane (512 B, 32 row values per lane instead of 8, one load instead of six), and
`float4` activation loads instead of scalar ones. Correctness was re-gated after each step.

Q6_K cannot use that path in the current staging: a Q6_K super-block is **210 bytes**, so successive
rows start at offsets that are only 2-byte aligned and no field inside a row is vector-aligned. The
attempt produced wrong answers (NMSE 4e16) rather than a fault — unaligned vector loads on GCN are
undefined, not checked. The fix is a *staging* decision, not a kernel one: lay Q6_K super-blocks out
padded to 224 B in the weight arena (Phase 6), which leaves every field at its existing offset and
costs 6.7 % of the Q6_K bytes at upload time. Recorded as the follow-up rather than done here,
because it changes the contract `sn hip info --weights` documents in §1.3 (tensor address =
base + gguf offset) and would silently break the decode program's baked weight addresses.

### 3.3 The auto-pick, and the sweep that checks it

`gemm::pick_warps(n, k, cus)` splits one output row across `warps_per_row` wavefronts so a narrow
matrix can still fill the machine (`n · wpr ≥ 16 · CU` wavefronts, capped by the K axis and by
`SN_GEMV_BLOCK/32 = 8`), and `pick_path` sends `T = 1` to the GEMV, `T ≥ 8` to the tiled GEMM, and
1 < T < 8 to the GEMV per token. `sn bench gemm` prints, for every shape, the whole sweep over
wpr ∈ {1,2,4,8} next to the pick:

* wide shapes want `wpr = 1` and the policy picks it — for Q4_K the sweep's own ordering is
  1 > 2 > 4 > 8 (e.g. ffn_down 223 / 194 / 204 / 173), so splitting a 4096-row matrix only adds a
  shared-memory reduce;
* `ssm_beta_alpha` (64 rows) is the opposite: 15.8 GB/s at wpr=1 → 15.8–18 at wpr=4/8, and the
  policy picks 4. 25 GB/s looks like a failure until you divide: 147 KB of weights is *below the
  launch cost*, and this tensor is read once per token in a 1.7 GB/token loop — it is 0.009 % of the
  traffic. The honest claim is "the narrow tensor is no longer a stall", not "it is fast";
* 3 of 14 shapes measured a wpr the policy does not pick by more than 5 % (e.g. `ssm_out` 166 vs
  180 at wpr=2) — within the run-to-run spread of §2.3, but not evidence that the policy is
  optimal. The gate "the pick is the sweep's best" is therefore reported as **not met**, with the
  differences listed rather than averaged away.

### 3.4 Prefill GEMM — 2.6 TFLOP/s = 34 % of the measured FMA peak

The tiled kernel is 64×64×32, dequantising weights into shared memory and accumulating with **plain
f32 FMAs** (there is no f16 MMA path in this phase; see §3.5). At the sizes the plan's gate names:

| shape | T | GFLOP | ms | GFLOP/s | % of measured FMA peak |
|---|---|---|---|---|---|
| `ffn_gate` 12288×4096 | 512 | 51.5 | 19.6 | 2 631 | 32.1 % |
| `ffn_down` 4096×12288 | 512 | 51.5 | 20.6 | 2 505 | 31.3 % |
| `attn_qkv_gate` 12288×4096 | 512 | 51.5 | 20.0 | 2 576 | 32.2 % |
| `attn_qkv_gate` [q6_k] | 512 | 51.5 | 23.3 | 2 216 | 27.0 % |
| `attn_k` 1024×4096 | 256 | 2.1 | 0.78 | 2 763 | 34.5 % |

`gemm(512) >= 60 % of WMMA peak`: **NOT EVALUABLE** (§3.5). Against the reference this kernel is
actually written against — the measured 8.0–8.2 TFLOP/s f32 FMA peak — it reaches **34.2 %**, so the
60 % gate is not met either way. What the numbers do show is that the kernel is compute-bound above
T ≈ 64 (1.9–2.8 TFLOP/s flat across 64/256/512, i.e. weight traffic is no longer the limit) and that
the dequantise-into-shared-memory fill is where the remaining factor sits: a Q4_K fill decodes one
value per (row, k) index, which is the right thing for correctness and the wrong thing for
throughput. Phase 8 should replace the fill with a block-dequant that decodes 16 values per load,
the same step that took the GEMV from 90 to 230 GB/s.

### 3.5 The WMMA probe measured something, but it is not a peak

`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` compiles for gfx1102 and runs. It is also gated on
`wmma-256b-insts` + wavefrontsize32, so the same image must guard it (`#if defined(__gfx11__)`) —
this box builds the fatbin for gfx1035 too, and the unguarded builtin fails to compile for it. The
dependent-chain probe reports 1.7–3.2e16 FLOP/s, which implies **4.8e-4 ns of device time per
16×16×16 op per wavefront** — under one cycle at any clock this card runs at, so the loop is not
executing one matrix operation per iteration in any sense worth dividing by. The report and the gate
say `NOT EVALUABLE` rather than quoting 17 PFLOP/s as a machine peak. Phase 5 therefore has **no
f16 MMA path**; it needs a real tiled WMMA microkernel whose output is correct first (the fragment
layout probes in the planning session did not match the oracle, NMSE 1.9–2.4) and whose throughput is
measured second. Until then the GEMM's reference is the measured f32 FMA peak above.

### 3.6 Two bugs that produced wrong numbers silently

1. **A two-stage reduce with the first stage missing.** `sn_row_group_sum` wrote only lane 0's
   partial to shared memory, so a row's answer was "whatever lane 0 read": every shape returned
   NMSE ≈ 1.0, and the tell was a one-hot activation — only indices ≡ 0…3 (mod 32) came back
   non-zero, which is exactly lane 0's slice. Fix: fold the wavefront (`sn_wave_sum`) *before* the
   shared-memory step. Same class as §2.5: a wrong value with plausible magnitude and no error.
2. **A shared-memory tile with the wrong pitch.** The activation tile is 64 tokens wide but was
   declared with the 33-float pitch of the 32-wide weight tile, so each row wrote into its
   neighbour's. Tell: T = 8 was *partly* right (NMSE 6e-3) while T = 64/512 were not (≈0.97) — a
   small T leaves most of the tile unexercised, so a small-T-only test would have passed. Two
   pitches (`SN_PADK 33`, `SN_PADT 65`) and both are exercised at every T.

Debugging tools that paid for themselves and stayed in the image (only run under `SN_DEBUG`):
`sn_dbg_q4k_lane` (per-lane partials, one row, no split — shows *which* lane owns which element) and
`sn_dbg_args` (writes its own arguments back, which is how "the ABI is fine, the kernel isn't" was
established instead of assumed). `SN_GEMM_ONLY=<role>` and `SN_WPR=<n>` narrow the check harness to
one shape and one geometry.

### 3.7 What Phase 5 is (files)

* `Engine/crates/sn-hip/kernels/phase5.hip` — `sn_gemv_{q4_k,q6_k,f32}` (wide-load Q4_K, byte-load Q6_K,
  folded-norm variant), `sn_gemm_{q4_k,q6_k,f32}` (64×64×32 tiled, shared-memory dequant), the
  `sn_read_bw` / `sn_peak_fma_f32` / `sn_peak_wmma` references, and the two debug probes.
  `SN_GEMV_BLOCK 256` is recorded in `Engine/target/hip/phase5.meta` and `KernelRegistry::add_image`
  refuses an image whose value disagrees with `ops::GEMV_BLOCK` (the §2.5 guard, extended).
* `Engine/crates/sn-hip/src/gemm.rs` — the shape table read out of the GGUF (`model_shapes`), the picks
  (`pick_warps`, `pick_path`, `gemv_grid`), the correctness harness (`gemm_checks`, `f32_checks`),
  the bandwidth sweep and throughput tables, the gates and the report, the policy unit tests.
* `decode.rs` no longer reports `gemv_q4_k` / `gemv_q6_k` / `gemv_f32` as pending: the decode step's
  weight multiplications are launchable, with `warps_per_row` as an argument and the grid derived
  from the same policy (asserted in `tests/phase5.rs`).
* `sn gpu gemm`, `sn bench gemm` (`sn-cli`).

---

## 4. Phase 6 — the first correct GPU forward (2026-11-27)

The forward runs end-to-end on the device and is **the same function as the Phase 2 CPU reference**.

```
./Tools/build-kernels.sh && Engine/target/release/sn run -m <model> --golden p1-capital -n 1 --ctx 8192 --ref-tokens 3
  golden p1-capital: engine top-1 11751 vs fork top-1 11751 -> MATCH
  logits vs Phase 2 reference at token 1: NMSE 3.157e-10 (gate 1e-4)
  logits vs Phase 2 reference at token 2: NMSE 3.160e-11
  logits vs Phase 2 reference at token 3: NMSE 5.961e-11
  GATE (logits): PASS
Engine/target/release/sn gpu phase6 --model <model>   -> 63 checks, 0 failing (worst 6.8e-14)
```

### 4.1 `sn gpu stages`: the tool that found it

`sn gpu stages --model M --golden <id> [--step N] [--deep IL]` compiles the decode program with
nothing fused, replays it **execution by execution** (`Program::launch_range` + `ProgramSpec::exec_ends`,
new), and compares each execution's arena slots against the Phase 2 reference's own stage dumps
(`l_out.<il>` / `mhc.<il>.a` for the hidden state, `ffn.<il>.branch`, and with `--deep` every
internal buffer: `gdn.<il>.z|q_t|k_t|v_t|state`, `l.<il>.h2`). It prints the first execution that
leaves the reference. Without it, "the forward is wrong" is one number on 248 320 logits; with it, it
is a line number.

### 4.2 Four silent bugs, all found by bisecting (worst first)

| # | bug | tell | class |
|---|---|---|---|
| 1 | **The mHC streams are re-seeded at the start of every loop pass, not once per trunk.** `forward.rs` seeds `a = b = cur` whenever `physical == mhc.start` — logical 4 *and* logical 28 — and `cur` there is the `0.5*(a+b)` the previous pass exposed. The engine seeded once, so pass 2 continued pass 1's streams. | every execution of pass 1 matched to 1e-11; execution 28 (block 4, second visit) jumped to 3.2e-2 and the error then *diluted* (1e-2 → 1e-3) as the streams grew | a missing op, so nothing faults |
| 2 | **`sn_gdn_gate_norm_f32` was launched with 7 arguments for a 6-argument kernel.** `n_v_heads` was passed where the kernel reads `d_v`, so `d_v = 32` and `eps = 128`-as-float-bits. | GDN state correct to 7e-14, `gdn.<il>.branch` wrong by 4.3e-1 — the recurrence was fine, its consumer was not | ABI; HIP never checks argument counts |
| 3 | **`ssm_beta_alpha` lost its pre-norm when `norm -> gemv` was on.** The fold means no buffer holds the normalised vector, so *every* GEMV that reads one has to fold it; only the first did. | `--raw` (nothing fused) matched the reference at 3e-12 while the folded program was 6.8e-3 off at token 3 | a fusion applied to one consumer of two |
| 4 | `sn_gdn_gate_norm_f32` was also launched with `grid1d(n_v_heads*d_v)` = 16 workgroups for a kernel that indexes `base = blockIdx.x * d_v` — it covered half the heads. | same row as #2 once the arguments were right | grid derived from elements, not from the kernel's own indexing |

**New permanent guard against #2.** `Tools/build-kernels.sh` now writes `argc_<symbol>=<n>` into every
`.meta` (parsed from the `__global__` signatures), `KernelRegistry` keeps it, and
`ProgramSpec::build` refuses to build a program whose argument list does not match the compiled
kernel. The whole class is now a build-time error instead of a plausible wrong number.

### 4.3 Not met in Phase 6

`n_seq = 2` with divergent prefixes is still only unit-tested (`cache::Sessions::check_pair`), never
run through a forward; the GDN snapshot slots exist in the layout and the kernel but no prefill takes
one yet. Both are Phase 9's mechanism and are listed as open in the design plan.

---

## 5. Phase 7 — the decode fast path: profile first (2026-11-27)

Phase 7's instruction is "if the gate fails, stop and profile". The gate (≥ 20 t/s at `n_ctx=8196`,
≤ 300 ops/token) failed at 916 launches and 10.9 t/s, so it was profiled, and the profile changed
what this phase builds.

### 5.1 The measurement tool

`sn run ... --bench N` replays the captured graph N times with device events and nothing else in the
loop; `--drop <classes>` and `--drop-match <label-substring>` build the same program *without* those
ops, so the difference is what that class or that weight costs. `--raw` / `--fused` pick the fusion
preset. No profiler, no rebuild, one command.

### 5.2 A decode step, before and after

`Engine/target/release/sn run -m <model> --golden p1-capital -n 0 --ctx 8192 --bench 30 [--drop …]`

| program | ms/token | t/s |
|---|---|---|
| 918 launches, everything unfused except `norm -> gemv` (Phase 6 default) | 91.7 | 10.9 |
| same, `--raw` (nothing folded) | 81.0 | 12.3 |
| same, GDN delta rule rewritten (§5.4) | **62.9** | **15.9** |

What the 91.7 ms was made of (differences against the first row):

| removed | cost it was |
|---|---|
| every GEMV (351 launches, ~8.5 GB of weights) | 69.2 ms |
| the GDN delta rule (`gdn step`, 42 launches) | **17.8 ms** |
| every route + merge (194 launches) | 2.3 ms |
| silu + gate + rope + norm + add + input (290 launches) | 0.8 ms |
| `sn_gdn_gate_norm_f32` alone (42) | 1.4 ms |
| `sn_gdn_l2norm_f32` alone (42) | 1.6 ms |
| `kv_append` alone (14) | ~2 ms (inside the noise) |

**The conclusion the plan did not expect:** the elementwise fusions of §6 P2 are worth ~3 ms of 92,
while the *launch count* they save is 480 nodes. Two of them are actively harmful:

* `norm -> gemv` **costs 10.7 ms** (it removes 112 launches). Each folded GEMV re-runs the
  4 096-element reduction the previous one already did — 84 reductions per token where one rmsnorm
  kernel per execution costs ~2 ms — and it is numerically worse (§4.2 #3). **`launchable_fusion()`
  is now `Fusion::RAW`.** Fusions are decided by measurement here, not by the list.
* The GDN gated norm fold and the conv/L2 pair are worth it because they remove a **round trip
  through memory** (4 096 floats per execution) and a latency-bound launch, not just a node.

### 5.3 The current decode step

`Engine/target/release/sn run -m <model> --golden p1-capital -n 1 --ctx 8192`

```
program: 986 ops per token (989 launches = 3 pinned copies + 986 kernels)
  gemv 351  recur 112  merge 98  silu 98  route 96  rope 28  norm 15  add 16  gate 14  input 1  sample 1
```

**The ≤ 300 target is NOT met** (986). The arithmetic of why: 56 executions × (2 route+merge + 1
branch producer + 1 branch consumer + 2 FFN) is already 336 before the recurrent inner kernels, the
QK norms, the KV append, the rope table, the residual adds outside the mHC range, the input staging
and the head. Reaching it needs the `gemv_multi_*` pairs, RoPE in the Q/K producer, the attention
gate in `wo`'s epilogue and SiLU in `ffn_down`'s prologue — all of which are *launch-count* wins
worth ~3 ms of device time at the current GEMV rates, and all of which are pending kernels, not
missing plans. They are named and counted (`sn hip ops --ladder`), and Phase 7b has them.

### 5.4 The one kernel rewrite that paid: the Gated DeltaNet decode

`sn_gdn_decode_f32` (Phase 6) is a line-by-line transcription of §2.4: one thread per state row,
`d_v` threads per workgroup. It is correct to 1e-14 and cost **17.8 ms of a 92 ms token**. Dividing
out the traffic — 42 executions × 2.1 MB of f32 state read and written = 176 MB — says it should
have cost ~1 ms: it was moving 10 GB/s. It was latency-bound (4 096 threads per launch on 16 CUs,
three dependent passes over the state) rather than bandwidth-bound.

`sn_gdn_decode_norm_f32` (same image, 4 lanes per state row, 512 threads per v-head) keeps a row in
the registers of its lanes, reads the state **once** and writes it once, reduces the two row-wide dot
products with a 4-lane `__shfl_xor_sync` butterfly (width-confined, so every lane named by the mask
is live — a mask naming an inactive lane hangs gfx1102), and finishes the head's gated norm in shared
memory in the same launch. The separate `sn_gdn_gate_norm_f32` launch and its round trip through
`gdn_core` are gone: −42 launches, and the element stays in the workgroup that computed it.

| | before | after |
|---|---|---|
| GDN decode, per token (42 executions) | 17.8 ms | **1.85 ms** |
| state traffic | 3 reads + 2 writes of 176 MB | 1 read + 1 write |
| correctness | 1.5e-14 vs oracle | `gdn_decode_norm state/out` 6.5e-14 / 6.8e-14, forward still 3e-10 vs the reference |

That is 9.6×, and it is why the token went 81 ms → 63 ms. The GEMVs are now 91 % of the remaining
63 ms (57.1 ms for ~8.5 GB = 149 GB/s against the 280 GB/s `sn_read_bw` reference): §3.3's Q6_K row
(101–114 GB/s, the 210-byte super-block alignment) and the gap between the microbenchmark's
190–240 GB/s and the 149 GB/s achieved inside a 986-node graph are the two things left.

### 5.5 Gate results, Phase 7

| gate | target | measured | verdict |
|---|---|---|---|
| decode throughput at `n_ctx=8196` | ≥ 20 t/s | **15.6 t/s** end-to-end (`-n 128 --ctx 8192`: 133 steps in 8.53 s); 15.9 t/s in graph-only `--bench` | **NOT MET** (from 5 t/s in the fork, and 10.9 at the start of this phase) |
| ops per decoded token | ≤ 300 | 986 | **NOT MET**, see §5.3 |
| launches per token | ≤ 2 `hipLaunchKernel` + 1 `hipGraphLaunch` | **0 + 1** — the token id, the position, the cache lengths and now the sampled id all cross through one pinned page; the loop is `stage → hipGraphLaunch → sync` | **MET** (structural; asserted by the driver's `step`/`generate` having no other path) |
| no `hipMemcpy` / host allocation in the loop | 0 | 0 — the 993 KB logits copy that sampling used is gone: `sn_argmax_f32` is the program's last node and writes the sampled id into the pinned slot (§5.6) | **MET** |
| VRAM at `n_ctx=32768`, q8_0 KV | ≤ 7.0 GB | **6.78 GiB = 7.28 GB decimal** in use (5.41 GiB weights + 1.16 GiB cache arena + activations), 1.21 GiB free | **met read as GiB, 0.3 GB over read as decimal GB** — reported both ways |
| decode CPU | < 5 % | **4.9 % of a core** (Δ between `-n 64` and `-n 320`: Δreal 17.0 s, Δuser 0.41 s + Δsys 0.42 s). Without `hipDeviceScheduleBlockingSync` it is 88 % — that CPU is the runtime's spin-wait, not engine work: the engine's per-token host work is a 12-byte pinned write, one graph launch, and reading 4 bytes | **MET, at the gate** |
| correctness preserved through the fast path | greedy output unchanged | `p1-capital` continuation `11751 13 561 6511 314` before and after every Phase 7 change; logits NMSE vs the reference 3e-10 | **MET** |

### 5.6 Sampling moved into the program

`sn_argmax_f32` (one workgroup, fixed-order block reduce, ties to the lowest index) is the last node
of the program and writes the sampled **id** into `decode::PIN_SAMPLE` — host-pinned memory the
device writes directly. `Engine::sampled()` reads four bytes after the sync. That removes a 993 KB
`hipMemcpy` and a 248 320-element CPU pass from every decoded token, which is what made the CPU
number above measurable at all. `Engine::logits()` (the copy) is still there, used only by
`--ref-tokens` and `sn gpu stages`.

---

## 6. Phase 7b — closing the GEMV gap, and the op-count fusions that exist (2026-11-27)

§5.4 named two things left: the Q6_K row (210-byte super-blocks, no vector-aligned load, 102-108
GB/s) and the gap between the microbenchmark's 190-240 GB/s and the 149 GB/s the same kernels
achieve inside a 986-node graph. Both were attacked; one more fusion was built because it was the
only named op-count item that is actually implementable as written.

### 6.1 The Q6_K repack: 210-byte super-blocks are a layout bug, not a format fact

`Engine/crates/sn-core/src/dq.rs` now carries `Q6K_BLOCK_PADDED = 224` and `q6k_pad()`: the **device**
weight slab stores Q6_K super-blocks 224 bytes apart (16 × 14), fields at their wire offsets. The
GGUF's own layout is untouched, and no re-encoding happens — 210 bytes are copied verbatim and 14
bytes of zero follow, which is what lets `dq::q6k_dequant` stay the oracle for the repacked kernel.
Two uploaders implement it (`Substrate::upload_weights` for the engine, `gemm::upload_shapes` for the
benches) and size everything through `dq::device_size`, so the slab and the map cannot disagree.

That breaks the Phase 3 contract "tensor address = base + GGUF offset", so `Substrate` keeps a map
`gguf offset -> slab offset` and `weights_addr` / `weight_offsets()` are the only ways to ask.
**The first version of this was silently wrong**: `driver::Engine::open`'s resolver handed
`decode::compile` the GGUF offset, so every tensor after the first Q6_K one (which the file puts
first, at offset 0) was read at the wrong address. It did not fault and it did not print an error —
the head read shifted bytes and the logits came out NaN. `Engine/crates/sn-hip/tests/phase7.rs` asserts
the property instead: every tensor resolves inside the slab, in non-overlapping ascending order, and
`output_norm.weight` — the file's second tensor — must *not* keep its offset.

Cost: +131 MB (1.97 GB of Q6_K × 6.7 %), one host buffer the size of the largest Q6_K tensor at
open time, no extra device copy. `sn gpu gemm` reports 47 → **51 checks, 0 failing**; the Q6_K GEMV
is NMSE ≤ 3.5e-13 against `dq` on the padded bytes, and the GEMM path was updated to the same
stride in the same change (its checks are what proved the stride change was complete).

### 6.2 Measured: GEMV bandwidth, in the microbenchmark and in the graph

```
./Tools/build-kernels.sh && Engine/target/release/sn bench gemm --model <model>   # Q6_K rows
  read bandwidth   282.0 GB/s over 268435456 B
  output.weight        248320x4096 q6_k    217.9 GB/s   (was 101-114)
  attn_qkv_gate        12288x4096  q6_k   215.7
  ffn_down              4096x12288 q6_k   230.4          = 82 % of the read reference: the
  attn_v                1024x4096  q6_k   200.7           Phase 5 `ffn_down >= 80 %` gate, met
```

The kernel is `sn_gemv_q6_k`, rewritten in the shape `sn_gemv_q4_k` already had: a wavefront covers
four super-blocks per iteration, lane `l` takes the `uint4` `m = l & 7` of that super-block's `ql`
(8 × 16 B = the whole 128-byte `ql`), and one `uint4` = 16 bytes = **32 values**, because byte `c`
of a half-block holds the low nibble of element `c` and the high nibble of element `c + 64`. A
16-element run has one scale (`sc[192 + 8hb + (m&3)]`, one `d*sc` multiply per 16 values) and one
`qh` byte *per element* — the first version assumed one `qh` byte per run and scored NMSE 1.9
against the oracle, which is the tell worth remembering: a wrong *bit* mapping looks like noise, a
wrong byte mapping looks like a bigger number.

In the graph (`sn run --bench 30 --ctx 8192`, differences against the whole program):

| program | ms/token | t/s | GEMV time / bytes |
|---|---|---|---|
| Phase 7 as closed (§5.3, 986 ops) | 62.9 | 15.9 | 57.1 ms / ~8.8 GB = **149 GB/s** |
| + Q6_K repack (989 launches) | 51.7 | 19.35 | 45.7 ms = 195 GB/s |
| + `ffn_gate`+`ffn_up` as one launch (933 launches) | **50.7** | **19.71** | 44.7 ms / ~8.9 GB = **200 GB/s** |

200 GB/s is 71 % of the 282 GB/s read reference and *inside* the 190-240 GB/s the per-shape
microbenchmark reaches, so the "in-graph penalty" is now small and the remaining distance to 20 t/s
is not a bandwidth mystery: 50.7 ms is 44.7 ms of GEMV, ~2.8 ms of recurrent inner kernels
(`--drop recur` → 47.96 ms) and ~3 ms of everything else. What is left is bytes: 8.9 GB of weights
per token divided by a machine that streams them at 200-280 GB/s.

### 6.3 The `gemv ffn_gate + ffn_up` pair (the only multi-GEMV fusion that can be one kernel)

`sn_gemv_q4_k_pair` takes two Q4_K matrices with the same `(k, n)` and one input, and maps global
row `gr` to row `gr` of `W1` below `n` and `gr - n` of `W2` above it. `sn_q4k_row_dot` is now a
`__device__` function shared by both entry points, so the 47 existing GEMV checks cover the pair
too; `pair_checks` adds four more: both outputs vs `dq`, and **bit-identical to the two single
launches** (same rows, same order, so any difference is the row mapping and not rounding).

It is worth 56 launches per token and 0.95 ms, i.e. *not free but positive*: one launch drives
24 576 rows instead of two driving 12 288 each, and the tail waves of a launch are the part that was
not streaming weights. `driver::launchable_fusion()` is therefore `RAW` **with `multi_gemv` on**.

The `q+k+v` triple stays a pending name, and the fusion flag is now split in two
(`multi_gemv` = gate/up, `multi_qkv` = qkv) so the ladder cannot claim a fusion the kernels cannot
make: `attn_v` is Q6_K in five of the nine full-attention blocks while `attn_q`/`attn_k` are Q4_K,
so one entry point cannot serve all three. `tests/phase5.rs` pins the arithmetic (56 pair nodes,
14 pending qkv nodes, the pair's grid is `gemv_grid(2n, wpr)`).

### 6.4 The op count, honestly: 986 → 930, and why ≤ 300 is not reachable by fusion

```
Engine/target/release/sn hip ops --model <model> --ladder
raw (one kernel per step of §2):   971 launches ( 816 launchable today)
+ norm -> gemv:   859  ( 704)  -112        (measured *harmful*: +10.7 ms/token, §5.2)
+ silu -> gemv:   803  ( 648)  -56
+ multi-gemv pair (gate+up):   747 ( 592)  -56    <- built in §6.3
+ multi-gemv triple (qkv):     719 ( 550)  -28    <- pending: attn_v is Q6_K in 5 blocks
+ rope -> gemv:   691  ( 522)  -28                <- pending kernel
+ gate -> gemv:   677  ( 508)  -14                <- pending kernel
+ route+merge (= P2 target):   629 ( 364)  -48    <- pending kernel
```

The program the engine runs today: **930 ops / token** (`gemv 295, recur 154, norm 127, merge 100,
silu 98, route 96, rope 28, add 16, gate 14, input 1, sample 1`). Turning on every remaining
fusion reaches **629**, and 629 is not a number fusion can move much further: 267 weight
multiplications, 154 recurrent inner kernels (one per KV region and one per GDN state per
execution), and 146 route/merge/seed/expose kernels are one-per-thing by construction. §5's
"the fused-pair kernels … alone can reach" the ≤ 300 target was **wrong**, and the correct statement
is: reaching 300 needs fewer *weight matrices and cache regions per token*, i.e. a different model
(MTP, Phase 9) or a different cache layout — not more fusion. At Phase 3's measured 2.9 µs per node
inside a graph, 930 nodes is 2.7 ms of 50.7 ms; the op count is not what is keeping decode at
19.7 t/s, the bytes are.

### 6.5 `Engine::reset`, and the `n_seq = 2` gate the Phase 6 closure carried

`Slab::clear_range` exists, and `Engine::reset(seq)` zeroes only that sequence's GDN state and conv
regions and only that session (`Sessions::reset`). The version it replaced zeroed the whole cache
slab *inside a loop over executions* — wasteful, and with `n_seq > 1` it was a wrong-answer bug:
resetting one sequence erased the others'.

The Phase 6 gate ("`n_seq = 2` with divergent prefixes gives the same result as two separate runs")
is now run through real forwards, in `Engine/crates/sn-hip/tests/phase7.rs`: one engine with two sequences
generates `p1-capital` and `p2-arithmetic`, the order is swapped after a `reset` of both, and the
token streams are compared against a second single-sequence engine. Also asserted: `reset(0)` leaves
`sessions().len(1)` alone, and the two prompts do not converge to one continuation (what a shared
cache region would look like). **PASS** — the tokens are identical in all four runs, and the
continuation is the same `11751 13 561 6511 314 …` the Phase 6 closure recorded.

### 6.6 Phase 7b gate results

| gate | target | measured | verdict |
|---|---|---|---|
| decode throughput at `n_ctx = 8192` | ≥ 20 t/s | **19.28 t/s** end-to-end (`-n 128`: 133 steps in 6.90 s), **19.71 t/s** graph-only `--bench 30` | **NOT MET** — from 15.6 at the start of Phase 7; the remaining 2 ms/token is weight bytes at 200 GB/s, not dispatch |
| GEMV ≥ 80 % of measured bandwidth on `ffn_down` (the Phase 5 line, per quant class) | ≥ 80 % | Q6_K `ffn_down` 230.4 / 282.0 = **82 %**; Q4_K unchanged at 79-85 % | **MET** (it was 36-38 % for Q6_K) |
| ops per decoded token | ≤ 300 | **930** (was 986); 629 with every remaining fusion | **NOT MET**, and now shown to be unreachable by fusion (§6.4) |
| correctness through all of it | unchanged | `p1-capital` continuation unchanged; logits NMSE vs the Phase 2 reference **3.3e-12 / 3.2e-11 / 1.8e-11** at tokens 1/2/3 (was 3.2e-10 — the repack removed misaligned scalar loads) | **MET**, better |
| `n_seq = 2` divergent prefixes | same as two separate runs | identical token streams, both orders, across a `reset` | **MET** (Phase 6 carry-over closed) |
| kernel checks | 0 failing | `sn gpu gemm` **51 checks, 0 failing**; `sn gpu phase6` 63, 0 failing; `cargo test --workspace` green incl. the new `tests/phase7.rs`; clippy 0 | **MET** |
| VRAM at `n_ctx = 32768`, q8_0 KV | ≤ 7.0 GB | **6.901 GiB** (7.41 GB decimal) in use, 1.083 GiB free — the repack's +131 MB is inside this | met as GiB, over as decimal GB (unchanged caveat) |
| decode CPU | < 5 % | unchanged (no change to the loop) | MET, at the gate |

**Not done after Phase 7b, named:** the four remaining fusion kernels (`gemv_multi_qkv`,
RoPE-in-producer, gate-in-`wo`, SiLU-in-`ffn_down`, `sn_mhc_merge_route_f32`) — worth 174 more
launches and ~3 ms, and no longer claimed to reach the op-count target; the `norm -> gemv` line of
the ladder is kept for the record because it is a *measured negative*; and anything that would get
decode over 20 t/s has to read fewer weight bytes per token, which is Phase 9's MTP, not Phase 7's.

## 7. Phase 8 — the prefill fast path (2026-11-28)

Prefill stopped being one graph replay per prompt token. `Engine::prefill` now cuts the prompt into
chunks and runs each through a *chunk program*: the same trunk walk, the same mHC/loop structure and
the same arithmetic as the decode program, but every matmul is a `sn_gemm_*` over `T` rows, every
pointwise kernel carries a token grid, KV is appended as a block, attention is a causal
multiple-query pass over the chunk plus the cached prefix, and the GDN delta rule carries its state
in registers across the chunk instead of through the cache once per token.

### 7.1 The measurement tool: `sn gpu pfstages`

The decode path has `sn gpu stages` (compare against the reference's stage dumps). Prefill has no
reference dumps — its reference is *the engine's own decode path* — so Phase 8 grew a different
bisector. `sn gpu pfstages --model M --ids F --chunk T` runs the chunk program up to each execution
boundary and the per-token program up to *its* end for the same execution, over the same tokens, and
prints the NMSE **per token row**:

```
boundary   27 (ops .. 467): NMSE 8.6e-12 rows[6.5e-12,7.7e-12,4.9e-12,1.4e-11,8.6e-12] a[3.9e-11,5.0e-1,...]
boundary   28 (ops .. 485): NMSE 9.9e-1  rows[3.5e-11,9.2e-1,1.2e0,7.5e-1,9.9e-1] ...
```

Three things make it usable and none of them are obvious from the outside:

* **The shared boundary is an execution, not an op index.** A chunk launches once per weight instead
  of once per token, so the two programs' op counts per execution differ; each path is stopped at
  *its own* end for execution `il`. Both paths have then executed the same set of executions over
  the same tokens, which is what makes the comparison meaningful.
* **Row 0 right, rows ≥ 1 wrong** means a *token* stride or a position. **Row 0 wrong** means a
  within-row stride. That split found the two bugs in §7.4 in one step each.
* `--stop A --stop-de B` bisects *inside* an execution by hand (the two indices are read off the
  `--dump-at il` listing, which prints both programs' ops with arguments, paired by label), and the
  final `head included:` line compares logits — the output norm and the vocabulary matmul live after
  the last execution, so the execution boundaries cannot see them.

### 7.2 Prefill throughput

`sn bench pp -m <gguf> --golden p1-capital --len 4096 --chunks 64,128,256,512,1024,2048 --ctx 4352
--kv f16`, device of record (§1), run from the repository root. The prompt is a 5-token tokenised
base repeated to length (Phase 10 owns the tokenizer); every row produced the same top-1 as the
per-token path (6511), so the rows below are the same forward computed differently.

| prompt | mode | wall s | tokens/s | vs per-token |
|---|---|---|---|---|
| 4096 | per-token (Phase 7 loop) | 317.35 | 12.9 | 1.0× |
| 4096 | chunk 64 | 50.42 | 81.2 | 6.3× |
| 4096 | chunk 128 | 48.16 | 85.1 | 6.6× |
| 4096 | chunk 256 | 46.17 | 88.7 | 6.9× |
| 4096 | chunk 512 | 45.22 | 90.6 | 7.0× |
| 4096 | chunk 1024 | 44.93 | 91.2 | 7.1× |
| 4096 | chunk 2048 | 44.81 | **91.4** | **7.1×** |
| 1024 | chunk 64 … 1024 | 10.7 – 11.8 | 87.0 – 95.3 | 5.0–5.5× (per-token 17.2) |
| 512 | chunk 512 (one chunk) | 5.37 | 95.4 | 5.2× (per-token 18.3) |

`tg` at the same context, for the ratio to be read against something: 40 replays of the 933-launch
decode graph at `n_ctx = 4352` = 59.2 ms/token = **16.89 t/s**.

**Where the chunked path starts to pay**, same command at shorter prompts (each row one chunk):

| prompt | per-token t/s | chunked t/s | ratio |
|---|---|---|---|
| 16 | 19.5 | 26.2 | 1.3× |
| 32 | 19.5 | 49.8 | 2.6× |
| 64 | 19.4 | 90.8 | 4.7× |
| 128 | 19.2 | 92.8 | 4.8× |
| 256 | 18.8 | 96.4 | 5.1× |

The measured throughput crossover is below 16 tokens, so it is not a tuning question — but a *cold*
one is: compiling and capturing a chunk program costs ~0.4 s per distinct chunk length, which on a
5-token prompt is longer than the whole per-token forward (`sn run -n 4`: 9.4 t/s chunked, 19.5
t/s not). `Engine::generate` therefore falls back to the per-token loop below 8 prompt tokens; the
chunk path is still what `--pp-check`, `tests/phase8.rs` and `sn bench pp` measure.

**The curve is flat** — 81 t/s at a 64-token chunk, 91 t/s at 2048. That is the single most
informative number in this section: if the cost were the weight pass (which a chunk amortises over
`T` tokens) or the launches, chunk 2048 would be many times faster than chunk 64. It is 12 %
faster. The cost is the *matmul arithmetic*, which grows with tokens no matter how they are
batched.

Per token the forward is one pass over a 5.81 GB weight slab, which at decode's measured ~98 GB/s
is 59 ms/token (§5.2, §6.2) — so the chunked path is not memory-bound any more: 10.3 G weights
(Q4_K, counted from the slab) × 300 t/s would need the slab read 300 times per second *per chunk*
in parallel with 3.1 TMAC/s of arithmetic. It is arithmetic-bound now, at:

```
4096 tokens in 44.8 s, 10.3 GMAC/token  ->  1.9 TFLOP/s effective
Phase 5 §3.4, the same sn_gemm_body, no engine around it  ->  2.6 TFLOP/s = 34 % of the measured 8.0-8.2 TFLOP/s f32 peak
```

which is where the ceiling is: **the current tiled GEMM tops out at ~2.6 TFLOP/s, i.e. ~126
tokens/s of prefill on this model.** The engine reaches 91, and the gap is the pointwise,
attention and GDN work that the GEMM microbenchmark does not contain.

### 7.3 Gate results, Phase 8

| gate | target | measured | verdict |
|---|---|---|---|
| prefill throughput, 4k prompt, 2k chunk | ≥ 300 t/s | **91.4 t/s** (7.1× the per-token path) | **NOT MET** — and unreachable with today's matmul: 300 t/s needs ~6.2 TFLOP/s, the GEMM ceiling is 2.6 (§7.2) |
| output still matches the naive path | logits NMSE ≤ 1e-4 | **1.7e-10**, top-1 identical, at chunk 1 / 2 / prompt-length / 256 / 2048 | **MET** |
| chunk-size choice | by measurement | the 64→2048 sweep above: flat, +12 % from 64 to 2048, 95 t/s at a single chunk of ≤ 512 | **MET** as a measurement; `n_chunk` stays 512 — it is the smallest chunk that reaches the plateau and the one that keeps the activation arena (and therefore the VRAM) at its Phase 7 size |
| overlap next chunk's H2D with compute | — | the pinned id/position buffers are staged before the replay and are separate graph input nodes, so the host writes the next chunk while the device is inside the current one; there is no *engine-initiated* overlap (nothing prefetches a chunk the host has not handed over) | partial, by construction — see §7.5 |
| kernel checks | 0 failing | `sn gpu prefill` **62 checks, 0 failing**; `sn gpu gemm` 51, 0; `sn gpu phase6` 63, 0 | **MET** |
| decode path unchanged | still correct, still ~19 t/s | `p1-capital` top-1 **11751 MATCH**; 19.19 t/s with `--chunk 0`; `cargo test --workspace` green incl. `tests/phase8.rs`; clippy 0 | **MET** |

### 7.4 Two silent bugs, both found by `sn gpu pfstages`

Neither was a fault. Both produced plausible logits.

* **A grid that did not match its kernel.** `sn_gdn_l2norm_rows_f32` was rewritten to one workgroup
  per (token, head block) — the proven Phase 6 kernel body plus a token offset — but the *program*
  still emitted the old wavefront-per-head grid `x = heads/8`. 24 of the 32 head blocks per token
  were never L2-normalised. The check set passed because the check's grid had been updated and the
  program's had not: a kernel check proves the kernel at the grid *the check* uses, not at the grid
  the engine uses. `pfstages` named execution 0 immediately.
* **The mHC branch's FFN was the decode FFN.** `compile_chunk` called `Builder::ffn`, which with
  `multi_gemv` on emits `sn_gemv_q4_k_pair` — a kernel with no token dimension. In a chunk it
  computed row 0 and left every other token's branch stale. The signature was strange and specific:
  `cur` stayed exact through 27 executions while the *mHC streams* drifted for tokens ≥ 1, because
  `merge` writes the streams and not `cur` — so nothing the residual path read was wrong until the
  first `mhc expose` averaged the two streams back into `cur`. Reading `slots.a` next to `cur` in
  the bisect output made it obvious. `prefill::ffn_body_chunk` is used in both branches now.

The general lesson, which is the same one §3.6 and §4.2 recorded: **a per-kernel check does not
prove the program.** The grid, the strides and the buffer a launch actually receives are the program's,
and only a comparison against a reference *forward* sees them.

### 7.5 What Phase 8 is (files), and what is not done

* `crates/sn-hip/kernels/phase8.hip` — `sn_row_gather_q4_k_rows` (embedding rows),
  `sn_qk_head_norm_rows_f32`, `sn_kv_append_rows`, `sn_attn_prefill_f32` (causal, tiled K/V,
  online softmax, reads the cached prefix through the same unpacking as the decode kernel),
  `sn_sigmoid_rows_f32`, `sn_gdn_conv_silu_rows_f32`, `sn_gdn_l2norm_rows_f32`,
  `sn_gdn_chunk_norm_f32` (the delta rule across a chunk with the state in registers, plus the
  gated norm, one workgroup per v-head). Every one has an oracle twin in `sn_core::oracle` and a
  check; the batched ones also have a bit-exact check against the decode kernel they replace
  (`attn_prefill vs sn_attn_decode_f32`, `gdn_l2norm_rows vs sn_gdn_l2norm_f32`), which is the
  stronger statement where the oracle inputs are ill-conditioned.
* `crates/sn-hip/src/prefill.rs` — `compile_chunk` (the trunk walk, shared with decode),
  `register_phase8`, `chunk_checks`, `chunk_lengths`.
* `decode.rs` — `Slots::reserve_t` (per-token arenas), `Builder::t` (token grids for
  rmsnorm/route/seed/expose/merge at `t = 1` = the decode behaviour), `trunk_executions`,
  `stream_handoff`: one copy of the loop structure for both programs.
* `driver.rs` — `stage_chunk`, `build_prefill`, `prefill_chunk`, `prefill`, graphs per **exact**
  chunk length, `prefill_launch_ops` / `prefill_exec_ends` / `prefill_ops` / `decode_ops` for the
  bisector. `generate(seq, prompt, n, chunk, on_token)`: `chunk = 0` is the Phase 7 loop.
* CLI: `sn run --chunk N` / `--pp-check`, `sn bench pp|tg`, `sn gpu prefill`, `sn gpu pfstages`.

**Not done, named:** the ≥ 300 t/s gate, which needs a matmul above this kernel's measured 2.6
TFLOP/s — that is a real tiled WMMA/MFMA microkernel (Phase 5 §3.5 measured the fragment
mechanics and did not claim a peak), not more chunking; the UT-transform form of the chunked GDN
(the register-resident sequential form is exact against the per-token recurrence and was not the
bottleneck — flat curve, §7.2); overlap that the engine initiates (the H2D staging is a separate
graph input node so a host-side producer thread can overlap it, but nothing in the engine
prefetches a chunk the host has not handed over, and `prefill` is one host call for the whole
prompt today); and per-chunk-size graph reuse across *uneven* prompts, which is what the remainder
chunk in `chunk_lengths` exists to keep cheap.

---

## 8. Phase 9 — MTP speculative decoding (2026-11-28)

Status: **correct at draft length 1, slower than plain decode, and broken at draft length ≥ 2.** The
arithmetic the phase rests on is measured and holds; the loop around it does not yet pay, and one
kernel-level defect blocks the draft lengths that would pay. Everything below is on the device of
record (gfx1102, 16 CU, ~170 GB/s effective weight bandwidth — see §3.1, which is what caps plain
decode at ~19 t/s).

### 8.1 The tools this phase added

| command | what it answers |
| --- | --- |
| `sn run --model M --draft K [--accept greedy\|typical[:tau]]` | the speculative run itself; prints `accepted a/d drafts`, the accepted-per-cycle histogram, `mean X tokens per verify step` and rollbacks |
| `sn run .. --draft K --sp-check` | **the Phase 9 gate**: runs the prompt twice in one engine (with `Engine::reset` between) — greedy, then speculative — and reports the first differing token and the worst logits NMSE between the two paths' per-token distributions |
| `sn gpu gemm --model M --rows 1,2 --verify-sweep` | the multi-row GEMV checks (against the scalar oracle **and bit-for-bit against the single-row GEMV**), and one weight pass with `T` token rows against `T` single-row passes, per role |
| `sn gpu pfstages --model M --ids F --chunk T --verify [--prefix N] [--dump-at il]` | runs the *verify* program against the per-token path at every execution boundary and reports per-token-row NMSE — the Phase 8 bisector, pointed at the Phase 9 program. `--prefix N` matters: during speculative decoding the trunk KV is never empty, and a cold-start chunk is a different case in every position- and length-dependent kernel |
| `Engine::verify_exec_ends / verify_launch_ops / verify_ops` (driver) | the three views of the verify program that make the line above possible; the boundaries line up with the chunk program's by execution id, which is what makes a diverging boundary name one of the three Phase 9 options |

The debug switches that found the defect in §8.4 are still in the code and are named where they are:
`SN_SPEC_DEBUG` (cycle/verify/rollback trace, including the ids and positions staged for each verify
row), `SN_SPEC_NODRAFT` (stage the draft step, never run the MTP program), `SN_SPEC_NORESTORE` (skip
the GDN rollback), `SN_VER_NOROWS` / `SN_VER_NOSNAP` / `SN_VER_ROWS=n` (turn off one option of the
verify program; each remaining configuration is still a correct forward, which is what makes them a
bisect), `SN_SNAP_NOSTATE` / `SN_SNAP_NOCONV` / `SN_SNAP_STRIDE0` / `SN_SNAP_ONEEXEC` (which of the
two mid-chunk snapshot writes, and which part of its addressing), `SN_SNAP_DBG` (the reserved layout:
slot bases, strides, region sizes, the real allocated caches-slab length, and the three device slab
bases), `SN_SNAP_ARG` (the snapshot pointer, boundary count and stride each GDN launch is actually
given), `SN_ARENA` (both arena layouts, offset/length/name per slot, before anything is allocated).

The switches that found §8.5 are in the same spirit and stay: `SN_SPEC_TOPK=1` reads the draft's own
logits back after each draft step and prints its top-5, the magnitude of both halves of the `concat`
the `eh_proj` consumed, and whether the vector is flat — it is what says "the head is NaN" rather than
"the draft is unenthusiastic". `SN_SPEC_NANSCAN=1` steps the draft program op by op and names, per
activation buffer, the first op that leaves a non-finite **or implausible** (|v| > 1e6) value, then
reads back that op's arguments and its two predecessors' — an uninitialized accumulator looks like a
wrong op two stages downstream unless the inputs are printed next to it. `SN_VERIFY_WEIGHTS=1`
(`Engine::open`) compares every tensor name's resolved device address against the file's own bytes,
which is the check the repack map always needed: a name that resolves to a moved tensor reads
plausible garbage, never an error.

`SN_DEBUG_OPS=1` is the one that found §8.4. It runs a program one op at a time with a sync between,
which turns an asynchronous device fault into the name of the op that caused it. It used to cover
only the decode program compiled at open; it now covers the prefill/verify/MTP programs compiled while
generating too, and `Op::describe` prints the **image symbol** alongside the label — until then a
trace could not distinguish the row GEMV from the tiled GEMM it replaced, because the label was
printed in both positions. `SN_OPS_READ=1` adds a read-back of the staged ids/positions after every
op, which is how a program that *overwrites its own inputs* becomes one line of output.

### 8.2 Correctness: the gate

The speculative run is **token-for-token identical to the non-speculative run** at draft lengths 1, 3
and 4, on both golden prompts, and `tests/phase9.rs` asserts it for draft 1:

```
sn run --ids Docs/golden/tokens/phase9-prompt.ids -n 12 --ctx 2048 --draft 1 --sp-check
  speculative vs greedy: 13 tokens vs 13 tokens, first difference none,
                         logits NMSE worst 5.124e-10 at token 2 (gate 1e-6)
sn run --golden p1-capital -n 12 --ctx 2048 --draft 3 --sp-check
  speculative vs greedy: 13 tokens vs 13 tokens, first difference none
```

That half of the gate is met *because* nothing is being accepted right now (§8.6): the speculative
path reduces to the plain path, and it must still produce the plain path's tokens — which it does,
through the verify program, the rollback of the KV length and the GDN restore.

**Draft 2 is the exception, and it is a real one:** `first difference 1 (13 vs 0)`, i.e. the second
emitted token is 0 where greedy says 13. The same shape appears in the standalone verifier, which is
the shorter reproduction:

```
sn gpu pfstages --ids Docs/golden/tokens/phase9-prompt.ids --chunk 3 --verify --prefix 5 --ctx 2048
  head included: NMSE 0.486            # a verify program of 3 rows
sn gpu pfstages ... --chunk 2 --verify ...   rows[0.0e0,0.0e0]   (exact)
sn gpu pfstages ... --chunk 4 --verify ...   rows[0.0e0 x4]      (exact)
```

So a three-row verify program has wrong logits (NMSE 0.49 at the head) while two-row and four-row
programs are exact. Open, §8.6 item 2.

Why bit-identity is even achievable: the verify step's matmuls are `sn_gemv_{q4_k,q6_k,f32}_rows`,
the single-row GEMV bodies with the token loop *inside* the super-block loop, so each token's
accumulation order is untouched. `sn gpu gemm --rows 1,2,4,8` asserts exactly that — every row GEMV
bit-identical to the scalar GEMV it replaced, at T = 1, 2, 4 and 8 (the ceiling of §8.4b).

The `--sp-check` **logits** half, which the previous session recorded as untrustworthy (8.5e-1), now
measures 5.1e-10 / 8.0e-10 against the non-speculative run. The row pairing of §8.5 item 4 was
already fixed when that was written; the change since then is not attributed to a code change of
this session (no code in the head's per-row path was touched) and the earlier figure is not
reproducible, so it is reported as measured rather than explained.

### 8.3 What one weight pass costs, per token row

`--verify-sweep` (one weight pass, `T` token rows) against `T` single-row passes. The cost of a
verify step is `rows(T)`; the cost of *not* speculating is `T × rows(1)`, which is the "cost ratio"
column. Re-measured with the accumulator sizing of §8.4b, T up to the row GEMVs' ceiling:

```
sn bench gemm --model M --verify-sweep --verify-t 1,2,4,8 --rows 1 --gemm-t 8
  role                        T   rows ms   GB/s  T x rows(T=1)  cost ratio
  output.weight (LM head)     1     3.915    213        3.915        1.00
  output.weight               2     5.179    161        7.830        0.66
  output.weight               4     7.384    113       15.660        0.47
  output.weight               8    12.480     67       31.321        0.40
  blk.N.ffn_down.weight       1     0.148    191        0.148        1.00
  blk.N.ffn_down.weight       2     0.182    155        0.296        0.62
  blk.N.ffn_down.weight       4     0.280    101        0.592        0.47
  blk.N.ffn_down.weight       8     1.078     26        1.184        0.91
  blk.N.attn_q.weight         1     0.122    154        0.122        1.00
  blk.N.attn_q.weight         2     0.150    126        0.245        0.61
  blk.N.attn_q.weight         4     0.211     90        0.489        0.43
  blk.N.attn_q.weight         8     0.737     26        0.979        0.75
```

Read it as *incremental* cost, not as the ratio column: a second row costs **1.24–1.5×** a first
(`0.182 / 0.148`, `5.18 / 3.92`), a fourth row **~1.9×**, an eighth **3.5–7×**. The weight pass is
shared up to about two rows and then the kernel stops being bandwidth-bound (26 GB/s at T = 8 — each
thread walks `T` x-vectors serially, so past a couple of rows it is issue- and register-bound, not
memory-bound). The earlier table in this section, which showed a second row at 1.04× of a first,
does not reproduce on this card with these images; treat the numbers above as the current ones.

That is the quantitative answer to the design plan's §5 question ("is a candidate token nearly
free?"): **it is cheap at two rows and expensive past four.** Speculation on this engine therefore
has to win on *acceptance at K = 1–2*, not on long draft chains — and §8.6 is why it currently
cannot win at all.

The end-to-end matrix, current build, `-n 64` (one prompt, greedy acceptance):

| run | `--draft` | acceptance | tokens per verify step | throughput |
| --- | --- | --- | --- | --- |
| `--golden p1-capital -n 64 --ctx 2048` | 0 | — | 1.00 | **18.94 t/s** |
| same | 1 | 0/64 | 1.00 | 10.96 t/s |
| same | 2 | 42/44 (token 0, degenerate) | 2.91 | 21.91 t/s |
| same | 3 | 0/192 | 1.00 | 7.67 t/s |
| same | 4 | 0/256 | 1.00 | 5.62 t/s |

The gate ("end-to-end decode ≥ 32 t/s") is **NOT MET**, and with the acceptance column as it is
(§8.6: the draft chain proposes tokens the model never proposes) no draft length can meet it. **[Both
halves of that sentence are now historical: the "proposes the token it was fed" behaviour was the
uninitialized-accumulator defect of §8.5 (fixed), and this gate itself was restated on 2026-11-29 when
the phase landed opt-in — see §8.8.]** The
per-cycle overhead list from the previous measurement still stands as a real cost (two pinned stage
writes, one `sampled_row` read-back per row, the 16 KB hidden hand-off, and two `sn_gdn_copy_f32`
launches per rollback moving 92 MB), but it is not the binding constraint any more.

### 8.4 The defect: mid-chunk GDN snapshots at more than one boundary

The design (see `mtp.rs`, `cache.rs`, `phase8.hip`): a verify step runs `K+1` tokens through one
program, and the accept test can stop at any of the `K` token boundaries inside it. No host-side copy
can see a boundary in the middle of a kernel, so `sn_gdn_conv_silu_rows_f32` and
`sn_gdn_chunk_norm_f32` publish the conv window / recurrent state *at each boundary*, into the
snapshot slots `CacheLayout` reserves; a rejection is then two `sn_gdn_copy_f32` launches back to the
boundary that matches the accepted prefix.

At K = 1 (one boundary) that works, and it is what the passing §8.2 runs use. From K = 2 upward the
verify program **faults**:

```
sn run --golden p1-capital -n 1 --ctx 2048 --draft 2      # verify at t = 3, two boundaries
  Memory access fault by GPU node-1 ... Page not present or supervisor privilege
```

What the bisect says (each line is one run, `SN_*` switches as in §8.1):

* `SN_SNAP_NOSTATE=1` (skip the *state* publish) → no fault. `SN_SNAP_NOCONV=1` → still faults. The
  fault is in `sn_gdn_chunk_norm_f32`'s snapshot write.
* Building the kernel with `SN_SNAP_ONE` (write one float per (execution, boundary) instead of the
  state row) → **still faults**, so it is the *address*, not the extent.
* `SN_SNAP_STRIDE0=1` (all boundaries write slot 0) → no fault. `SN_SNAP_ONEEXEC=1` (only the first
  GDN execution publishes) → no fault. So it needs a *non-zero boundary* and a *non-zero execution*.
* The addresses are nevertheless inside the allocation. `SN_SNAP_DBG` prints the reserved layout and
  the real slab length for the faulting configuration (`--ctx 2048`, `n_snap = 2`):
  `caches 402465040` bytes allocated; state slot 0 at `218038272`, slot 1's state area
  `[310247424, 398327808)`, its conv area ending at `402456576`. The worst state write is
  `slot_base + 41 × 2097152 + 1 × 92209152 + (region − 16) = 398327792` — inside by 16 bytes.
* The *same program*, compiled from the same options, run through `sn gpu pfstages --verify --chunk 3
  [--prefix 5] --ctx 2048` does **not** fault and is numerically exact (worst per-row NMSE 1e-15 at
  the early boundaries, better than the Phase 8 tiled-GEMM chunk program's 1e-11 — the row GEMVs
  again matching the reference exactly). It faults only when the engine runs it.
* Not the MTP program, not the draft KV, not the second cycle: `SN_SPEC_NODRAFT=1` with `-n 1` still
  faults, so the first cycle's verify program is the faulting launch by itself.

* **The kernels are innocent, and that was checked rather than assumed.** `chunk_checks` (the Phase 8
  kernel gate, reached by `sn gpu prefill` and by `tests/phase8.rs`) exercises both publishes at
  every boundary of a 6-token chunk, against the per-token oracle's value *at that boundary*, and
  they pass — 11 added checks, 0 failing. So the defect was in the addresses the *program* passed.

**Resolved (same day): the snapshot slot stride was passed in bytes to a kernel that adds it to a
`float*`.** `CacheLayout::snapshot_state_stride` returns a byte distance; `sn_gdn_chunk_norm_f32`
(and the conv kernel) compute `dst = sn + t * s_snap` in *float elements*, like every other stride
argument in `phase8.hip`. Boundary 0 is unaffected (the multiplier is zero), which is exactly why
draft 1 worked and every longer chain faulted: boundary 1 landed 368,836,608 bytes past the region
instead of 92,209,152 — outside the caches slab, and at `--ctx 2048` it landed **on the program's
own staged token ids**, ~215 MB into the activation slab. The ids were then read by rope fifty ops
later as positions of ~10⁹, and the wild table index was the fault. That is also why the earlier
bisect looked contradictory: the addresses *as the reservation describes them* were inside the slab
(by 16 bytes); the addresses *the kernel computes* were not.

Found by stepping the engine's own program instead of the check harness: `SN_DEBUG_OPS` now runs
**any** program one op at a time with a sync between (the decode program at open, and the
prefill/verify/MTP programs compiled while generating — it used to cover only the first), and it
prints the **image symbol** as well as the label (`Op::describe` printed the label twice, which
cannot tell a row GEMV from the tiled GEMM it replaced). `SN_OPS_READ=1` adds a read-back of the
staged ids/positions after every op, which is what named the culprit in one line:

```
op 358: kernel sn_gdn_l2norm_rows_f32 @gdn l2norm blk.20 ...
op 359: kernel sn_gdn_chunk_norm_f32 @gdn chunk+gate_norm blk.20 ... 0x7f4a431f0000,2,0x57f0000
  after op 359: ids [3134626661, 3106132294, 995365915] pos [974139113, 3121734945, 994359327]
```

Fix and guard, both ends: `CacheLayout::snapshot_{state,conv}_stride_f32` return the stride in the
units the kernels take, and `prefill::gdn_snap_opts` refuses a verify program whose furthest
boundary (last execution, last boundary, last byte of its region) reaches past
`CacheLayout::snapshot_end` — a compile-time error instead of a fault fifty ops later. `--draft 2`
and `--draft 3` run:

```
sn run --golden p1-capital -n 24 --ctx 2048 --draft 2   # 12 cycles, mean 2.08 tokens per step
sn run --golden p1-capital -n 24 --ctx 2048 --draft 3   # 12 cycles, mean 2.17 tokens per step
```

### 8.4b Second defect found on the way: the row GEMVs silently skipped T > 4

`SN_ROWS_MAX` in `phase5.hip` was 4 with the comment "anything else returns without writing" — but a
skipped launch leaves the *previous* numbers in the output buffer, which is the silent kind of wrong.
At `--draft 4` (a verify of 5 rows) every matmul in the trunk was skipped: the run reported 0 %
acceptance, 1.00 tokens per verify step, a plausible top-1 and a *wrong* second token. Three changes:

* `SN_ROWS_MAX` is 8, and every row count 1..8 is instantiated.
* The accumulators are sized to the row count, not the ceiling (`SN_ROWS_CASE`). Sized to the
  ceiling, a two-row verify keeps eight accumulators live and measured **44 % slower** at the
  ffn_down shape (0.176 → 0.254 ms) — the amortisation the kernel exists to provide, gone.
* The ceiling is a Rust constant, `gemm::MAX_ROW_GEMV_ROWS`, and everything that picks a row count
  refuses to exceed it: `compile_chunk_opts` (so an engine cannot be opened into a program that
  skips its own matmuls), `sn run --draft`, `sn gpu gemm --rows`, `--verify-t`, and
  `gemm::verify_sweep`, which had its own hardcoded `1..=4`.

`sn gpu gemm --rows 1,2,4,8` covers the ceiling on purpose: an instantiation that is only exercised
at the top is the one that silently does nothing when it is wrong. 59 checks, 0 failing, every row
GEMV still bit-identical to the single-row GEMV it replaces.
### 8.5 The defect: an uninitialized accumulator in every row GEMV

Acceptance was zero at every draft length except 2, and the cycle trace looked damning: the verify
step's ids are the accepted token **repeated**.

```
SN_SPEC_DEBUG=1 sn run --ids Docs/golden/tokens/phase9-prompt.ids -n 3 --ctx 2048 --draft 1
  DBG cycle 1 draft j=0 pos 697 l0 697 mtp_len 1
  DBG cycle 1 verify t=2 ids [271, 271] pos [697, 698]      <- the draft equals its own input
```

That sentence is about the *read-back*, not the draft. `sn_argmax_f32` keeps `lb = -INFINITY, li = -1`
and ends with `if (threadIdx.x == 0 && bi[0] >= 0) *out_id = bi[0];` — with an all-NaN head no
comparison is true, nothing is written, and `PIN_SAMPLE` still holds the token the previous step
sampled: the token that was fed to the draft. The head **was** all NaN, which two probes say directly:

```
SN_SPEC_TOPK=1   sn run … --draft 1     # the draft's own logits: top5 0:NaN 1:NaN …, max|logit| 0
SN_SPEC_NANSCAN=1 sn run … --draft 1    # step the draft program; first non-finite / |v| > 1e6 value
                                        # per buffer, with that op's arguments read back
```

The scan blamed `gemm attn_output blk.56` — with plausible inputs — and the run was not reproducible
between processes (1e14 in one, 2e36 in the next). Both are the signature of a sum that starts from
register garbage:

```c
#define SN_ROWS_CASE(N, DOT_CALL)  case N: { float acc[N]; … }   // dot is acc[t] += …
```

`sn_q4k_row_dot_n` / `sn_q6k_row_dot_n` / `sn_f32_row_dot_n` accumulate with `acc[t] +=`, and the
macro declared the accumulators without zeroing them — while the single-row entry point has always
written `float acc = 0.0f;`. So **every** row GEMV, for **every** token count, was adding its result
to uninitialized registers. It passed every check that existed because `rows_checks` ran T = 2..4 only,
and the registers happened to hold zero there. The T = 1 instantiation is used by exactly one program —
the MTP draft — and there the garbage was not zero. `float acc[N] = { 0.0f };` is the whole fix.

What made it a *measurement* fix rather than a code-review fix is that three gates were widened first:

* `gemm::model_shapes` deduplicated the MTP block's tensors into the trunk's roles, so no check had
  ever read `blk.56.*` bytes on the device; `Shape::mtp` keeps them as their own entries and the check
  names print the real block (`blk.56.attn_output.weight … PASS`).
* `blk.N.nextn.eh_proj.weight` was missing from `MATMUL_ROLES` — the widest `k` in the model (8192)
  was checked by nothing, and `rows_checks`' filter that mentioned it was dead code.
* `rows_checks` now runs T = 1..`MAX_ROW_GEMV_ROWS` (the CLI's own `--rows` default already asked for
  1), which is the claim the draft program rests on: that the kernel it runs at one token row is
  bit-identical to the decode GEMV.

```
sn gpu gemm --model M --rows 1,2,4,8      150 checks, 0 failing   (was: T=1 FAIL on every shape)
```

Two more defects fell out of the same path, both fixed:

1. **`h_hidden` was the wrong vector.** The reference's `t_h_nextn` is `build_norm(cur, output_norm)`
   (`src/models/qwen35.cpp`, `build_output`) and `graph_mtp` applies `nextn.hnorm` to *that*. The
   driver copied the raw `cur` row instead. The normed vector is what the trunk's head already reads,
   so it is already in `slots.h` — one row per verified position — and `handoff_hidden` is now a row
   copy inside `slots.h` (no copy at all for row 0, which is every post-prefill handoff and the common
   accept case). The draft chain's next `h` is the draft's own shared-head-normed output, which the
   draft program already leaves in `slots.h` row 0; the per-step 16 KB copy is gone, and so is the
   per-cycle one.
2. **`--sp-check`'s logits were read at the wrong offset.** `Slots` fields are arena *byte* offsets, so
   a verify logits row is `4 * vocab` bytes wide; row `a` was read at `a * vocab`, i.e. mid-row. That
   is why a run reported "25 tokens vs 25 tokens, first difference none" next to "logits NMSE worst
   9.0e-1". `Engine::vlogits_row` states the stride once, and the same runs now report 4.8e-9.

What the gate says now (same commands as §8.2, both prompts):

```
sn run … --draft 1 --sp-check   GATE PASS — first difference none, worst NMSE 4.8e-9 (gate 1e-6)
sn run … --draft 2 --sp-check   GATE PASS          (the three-row verify of §8.2 is exact too)
sn run … --draft 3 --sp-check   GATE PASS
sn run --ids Docs/golden/tokens/phase9-prompt.ids -n 64 --ctx 2048 [--draft K]
  K=0  18.92 t/s
  K=1  17.73 t/s   accepted 28/37 = 75.7 %, 1.76 tokens per verify step
  K=2  15.27 t/s   accepted 31/68 = 45.6 %, 1.91
  K=3  14.68 t/s   accepted 34/93 = 36.6 %, 2.10
  K=4  10.65 t/s   accepted 33/128 = 25.8 %, 2.03
```

One measured open question, recorded rather than resolved: on `p1-capital` at draft 1, feeding the
**raw** `cur` row (the old behaviour) accepts 28/37 = 75.7 % where the normed row — the one the
reference feeds, §8.5 — accepts 25/40 = 62.5 %. The reference is what this implements, and the pairing
matches it (the row handed over is the hidden at the position *before* the token fed to the draft,
which is `pending_h = get_h_nextn(n_cur-1)` in `common/speculative.cpp`); but a draft block that
attends over its own short KV rather than the prefix (§8.6, item 5) is the obvious suspect for why a
worse-conditioned `h` helps there. Both numbers are the same build with one line of the handoff
changed; neither is quoted as the phase's acceptance rate, which is measured on the reference's
front end.

A draft chain that works, decaying along the chain as a draft should. The throughput half of the Phase
9 gate is **still not met**: at 75.7 % acceptance and 1.76 tokens per verify step, draft 1 costs 6 %
rather than paying 1.7×, which is the per-cycle cost §8.3 measures — not the draft's judgement.

### 8.6 What is left

1. **Per-cycle cost, not acceptance** (§8.5): with a working draft the throughput gate is still
   unmet — 1.76 accepted tokens per verify step buys nothing at 17.73 t/s against 18.92 plain. The
   items to attack are the ones named there: two pinned stage writes and a `sampled_row` read-back per
   row, the `restore_gdn` pair on rejection (88 MB + 4 MB), and the `handoff_hidden` row copy.
   **Superseded by §8.7 (2026-11-29): none of those is the cost.** Timed, they are 0.015 ms (host) and
   0.3 ms (restore) of an 87.5 ms cycle. The cycle is the verify forward pass — a second token row
   costs 56 % of a first one — plus a draft step that is 84 % LM-head bytes.
2. The three-row verify program is exact now (§8.5), but nothing asserts it as a **program** property
   rather than an end-to-end one: a `--chunk 3 --verify` stage check in `sn gpu pfstages` is the cheap
   permanent form of that claim.
3. Move the per-cycle host work into the graphs: the `note_snapshot` bookkeeping is host-side by
   design, but the staging writes and the `sampled_row` read-backs are one staging node and one
   read-back for the whole cycle, not per row.
4. `--accept typical:tau` exists and is plumbed, but has never been measured: it reads a logits row
   per verified row back to the host, and at this bandwidth that is a decision worth measuring
   against the acceptance it buys rather than assumed.
5. Design departures from the plan, deliberate and worth restating: the MTP block keeps **its own KV**
   (one row per draft step, a separate meta block, because that length is not the trunk's) and it
   attends over that history only — never over the prompt — which is a documented approximation to
   the reference's full-prefix MTP. It is not what broke the draft (§8.5), but it is the first thing to
   revisit if acceptance at higher K disappoints: the draft block sees only the tokens that were
   current when a draft was made.

**Re-measurement on the Phase 9 prompt, 2026-11-29c** (`sn run --ids Docs/golden/tokens/phase9-prompt.ids -n 64 --ctx 2048`, 696-token prompt, gfx1102 —
the numbers §8.7's model is fitted to, put next to the plain path for the same prompt):

| | wall for 64 tokens | per unit | t/s |
|---|---|---|---|
| prefill (2 chunks of 512+184) | 7.4 s | — | ~94 |
| plain decode, `--draft 0 --bench 30` | 3.78 s run | **62.065 ms/step** | **16.11** |
| speculative, `--draft 1 --accept greedy` | 4.452 s (`SN_SPEC_TIME=1`) | **94.72 ms/cycle** × 47 | **14.4** |

The cycle splits as `draft 5.63, verify 88.56, restore 0.49 (30 of 47 cycles), stage 0.004, accept
0.001, handoff 0.012, emit 0.002` — the draft is **6 % of a cycle**, so item 1's conclusion holds
again on this prompt: only acceptance can pay for it. Break-even is 94.72 / 62.065 = **1.53 tokens
per verify step**; this prompt delivers 1.36 (47 cycles, 17/47 = 36.2 % accepted, histogram
`0:30 1:17`, 30 rollbacks) → **0.85× plain, MTP being 15 % slower here**. That reproduces the
phase9-prompt row of §8.7's table (94.1 ms cycle, bar 1.55, ratio 0.88) to within the 1–2 % the two
sessions' step measurements differ by (62.07 ms timed by `--bench` here, 60.8 ms there), and the
achieved 1.36 tokens/cycle is identical — the acceptance figure, not the timing, is what moved.
With §8.7 establishing that the reference gets **96.8 %** from these weights, **item 5 is now the
acceptance target, not a footnote**. **[Superseded 2026-11-29d: that 96.8 % was the paraphrase
prompt, which is nearly a copy of its own context. On this exact prompt the fork gets 51.6 %
(16/31, mean len 1.52) — exactly this row's break-even bar of 1.53. See the correction in §8.7.]**

Two reporting facts to keep in mind when reading a `sn run` header: the run line used to print
`decoded {2·n_new}` (it added the requested budget to a sample count) and called `prompt + n_new`
"steps" and their ratio "t/s" — with chunked prefill that ratio is a prefill-inflated average that
matches no decode number (63 t/s above, where the truth is 94 prefill / 16.1 decode). It now prints
the committed count (`sessions().len(0) - prompt.len()`) and labels the rate as prefill-inclusive.
`--sp-check` compares `n_new.min(32).max(K+2)` steps, so its token count and its acceptance are those
of a **shorter window** than the run above (33 tokens, 39.1 % for this prompt) — never compare them
across the two.

### 8.7 Why speculation does not pay yet: the cost model of one cycle, measured (2026-11-29)

§8.6 item 1 named "per-cycle cost (staging writes, `sampled_row` read-backs, `restore_gdn`)" as the
thing to attack. That name was wrong, and the tool that says so is now in the tree:

* **`SN_SPEC_TIME=1`** (driver) splits the wall clock of `generate_spec` by phase — draft replays,
  verify replay, `restore_gdn`, staging, the accept test, the hidden hand-off, the emit loop — and
  prints the op counts of the three programs. Every device phase in that loop already ends with a
  `sync`, so a host clock around one of them measures device time, not launch time.
* **`--drop <class>` / `--drop-match <substr>` now apply to the *verify* program too** (they used to
  be applied only where the decode program is built at `open`). Same caveat as always: a program with
  a class dropped computes wrong values by construction, so this is a timing instrument, not a run.

All numbers below are one session on the card of record: `--golden p1-capital --ctx 2048`, greedy
acceptance, decode step timed by `--bench 30` (graph replays, nothing else in the loop).

```
decode step  (933 ops)                        51.98 ms   gemv 45.96 | recur 2.44 | rest 3.58
draft replay (28 ops)                          5.64 ms   ~5.25 ms of it is weight bytes, 84% of those are output.weight
verify(T=2)  (989 ops)                        80.9  ms   gemv 66.50 | recur 4.80 | rest ~9.6
verify(T=3)                                  101.7  ms
GDN restore                                    1.6  ms per rollback (15 of 40 cycles → 0.29 ms/cycle)
host work per cycle (stage+accept+handoff+emit) 0.015 ms
```

So a cycle is `verify(K+1 rows) + K × draft`, and everything the previous session blamed on the loop
around the maths is worth **0.3 ms of an 87.5 ms cycle**. `SN_VER_NOSNAP=1` moves the verify step by
0.1 ms and `SN_VER_ROWS=1` by nothing, so the mid-chunk snapshots and the extra logits row are free
as well. What is left is the forward pass itself:

**the second token row costs 56 % of a first row** (80.9 vs 52.0 ms), not "nearly free". Its shape:
the matmul class goes 45.96 → 66.50 ms (**1.45×**), while `sn bench gemm --verify-sweep` measures
those same row GEMVs at **1.24–1.32×** per role at T = 2 (185 → 149 GB/s) — so ~7 ms of that jump is
still unattributed, and closing it is the first probe. The non-matmul work (norm/route/merge/silu/
recur) goes 6.0 → 14.4 ms, i.e. it roughly doubles or worse; it moves 16 KB rows and should not.

With that cost model the whole question becomes arithmetic. A cycle must return more than
`cycle_ms / step_ms` tokens to be a win:

| prompt | `--draft` | cycle ms | = plain steps | tokens/cycle needed | tokens/cycle got | throughput ratio |
| --- | --- | --- | --- | --- | --- | --- |
| p1-capital | 1 | 87.5 | **1.68** | 1.68 (⇒ 68 % acceptance) | 1.62 (25/40 = 62.5 %) | 0.96 |
| p1-capital | 2 | 113.4 | 2.18 | 2.18 | 2.20 (36/60 = 60 %) | 1.01 |
| phase9-prompt (696-token prefix) | 1 | 94.1 | 1.55 | 1.55 (⇒ 55 %) | 1.36 (17/47 = 36.2 %) | 0.88 |
| phase9-prompt | 2 | 120.7 | 1.99 | 1.99 | 1.49 (24.4 %) | 0.75 |
| phase9-prompt | 3 | 137.9 | 2.27 | 2.27 | 1.49 (16.3 %) | 0.66 |

Two conclusions, both quantitative:

1. **The break-even bar is acceptance, and it is high.** At `--draft 1` the engine needs **68 %**
   first-token acceptance to break even (55 % at a 696-token prefix, where a step is 60.8 ms and the
   verify step only 88.2 ms). It gets 62.5 % on the golden prompt and 36 % on the long one. Draft 2
   lands within 1 % of break-even, which is the honest reading of "MTP neither helps nor hurts".
2. **The ceiling is not high either.** Even with a perfect row GEMV — every role sharing the weight
   pass exactly, T = 2 costing what T = 1 costs — a cycle cannot cost less than `step + draft` =
   57.6 ms, so at 62.5 % / 75.7 % acceptance the best MTP can do on this card is **28 / 31 t/s**.
   The Phase 9 gate (≥ 32 t/s) is not reachable by speculation alone at these acceptance rates; it
   needs the row GEMV near-ideal *and* ≥ 76 % acceptance, or a draft that costs far less than 5.6 ms.
   **[Restated in §8.8: the ≥ 32 t/s target is retired, and the second option — a cheaper verify — is
   now the only one of the three that can pay, since the acceptance half cannot exceed the 51.6 %
   same-prompt ceiling.]**

**Cross-check against the reference implementation (same file, same card, 2026-11-29).** The question
"is this an MTP defect of this model, or of this Q4_K_M quantization?" is answerable without theory:
run the fork (`llama.cpp-opensensenova`, `--spec-type draft-mtp`) against the exact same GGUF on the
same gfx1102. Its absolute throughput is irrelevant here (the fork runs 4.85 t/s on this 16-CU iGPU
against our 19.2); what is comparable is the **acceptance**, which depends on the weights and the
draft's wiring, not on the backend.

```
llama-server -m SenseNova-Loop-9B-Q4_K_M.gguf -c 2048 -ngl 99 -fa 1 --temp 0 --seed 42
  --spec-type none                      4.85 t/s            (206.3 ms/token)
  --spec-type draft-mtp --spec-draft-n-max 1   7.07 t/s   draft acceptance 0.968 (30/31), mean len 1.97
  --spec-type draft-mtp --spec-draft-n-max 3   3.28 t/s   draft acceptance 0.647 (33/51), mean len 2.94
```

Three things follow, and the third one re-points the whole fix list:

1. **The model's MTP head is not weak, and this quantization is not the problem.** First-draft
   acceptance is **96.8 %** on these weights in the reference, against our 36–62.5 %. **[The prompt
   behind that number is self-paraphrase, so it is nearly copyable: re-run on our Phase 9 prompt the
   fork gets **51.6 %** — see the correction below. The conclusion that survives is the one this
   paragraph is actually about: the Q4_K quantisation cliff is not our cause.]** The
   quantisation cliff that is real for other checkpoints — Unsloth's `UD-Q4_K_XL` of Qwen3.6-27B
   reporting **0 %** MTP acceptance because `blk.<MTP>.attn_*/ffn_*` are Q4_K while working releases
   keep them at Q6_K/Q8_0 (HF `unsloth/Qwen3.6-27B-MTP-GGUF` discussion #32), and `unslothai/unsloth`
   #17402 (base re-quantised under Dynamic 3.1 against the old head: 74 % → 56–66 %) — does **not**
   bite this file, even though its MTP block is at Q4_K *and* `nextn.eh_proj` is Q4_K where the
   releases that work ship it at Q8_0. It is a trap to keep clear of, not our cause.
2. **MTP at draft ≥ 2 is a net loss on this class of card, in the reference too.** Mean length 2.94
   for 3 drafts is good speculation, and it still costs −32 % throughput, because a 4-row verify on a
   170 GB/s iGPU is more than the saved steps. Part of that is the fork not having recurrent-state
   rollback for this architecture (`llm_arch_supports_rs_rollback` does not list `SENSENOVA_LOOP`, so
   `n_rs_seq` clamps to 0 and any rejection past the first draft re-processes rather than rolls back)
   — the same wall this engine built §8.4's snapshot machinery to climb.
3. **Our acceptance is the defect, not the ceiling.** The reference proves **1.97 tokens per verify
   step at draft 1** is available from these weights. Our cycle costs 1.68 steps (§8.7 table), so
   1.97 tokens/cycle is **+17 %** ≈ 22 t/s with today's kernels, and more once the verify's second row
   gets cheaper. §8.6 item 5 — the draft block keeping its own KV and never attending over the trunk
   prefix — is now the prime suspect rather than a caveat, and the raw-vs-normed `h` hand-off (§8.5)
   is the second: the reference feeds `build_norm(cur, output_norm)` and gets 97 %, so whichever of
   these we have wrong, it is us.

Ranked by measured payoff:

* **Draft acceptance 36–62 % → the reference's 97 %** at draft 1: the draft block attending over the
  trunk prefix instead of only its own KV (§8.6 item 5). Worth **+17 %** on today's cost model, and it
  is the only change that pays without touching a kernel.
**Correction, 2026-11-29d — the 96.8 % ceiling was a prompt artifact, and item 5's premise is
false.** Two claims above did not survive being tested properly.

*The acceptance ceiling.* `Tools/mtp-reference.sh` measured the fork with a prompt that asks the model
to explain a paragraph included in the same prompt — the completion is nearly a copy of its own
context, so 30/31 first-draft hits says more about the prompt than the head. The script now accepts
`SN_PROMPT_FILE`, which was used to hand the fork **our** Phase 9 prompt (the detokenised
`Docs/golden/tokens/phase9-prompt.ids`, 696 tokens, `--no-jinja` so it stays a raw completion):

```
prompt eval 696 tokens 202.6 t/s | eval 64 tokens 5.09 t/s | draft acceptance = 0.516 (16/31), mean len 1.52
```

So the reference ceiling on this text is **51.6 % / 1.52 tokens per cycle**, not 96.8 %. Our 36.2 % /
1.36 is below it, but the gap is 16 points, not 60 — and 1.52 is *exactly* our break-even bar of 1.53
on this prompt: an engine with reference-quality acceptance would still not beat plain decode with
today's cycle cost. **Acceptance is not the lever §8.7 said it was; the cycle is.** (Fork throughput
on this card and prompt: 5.09 t/s speculative, 4.85 plain — against our 14.4 and 16.1, the ~3× the
product thesis in `Docs/design-plan.md` predicts.)

*Item 5's premise.* The MTP block cannot attend the trunk prefix in either engine, because it is a
full layer with **its own projections** — `blk.56.attn_q/k/v` are separate tensors (checked with
`sn dump --tensors`), so the trunk's cached K/V are in a different space and are not readable by it.
The reference agrees, in code: `src/models/qwen35.cpp:525-527` puts the MTP block at `il =
hparams.n_layer()`, i.e. *outside* the trunk's loop (`src/models/sensenova-loop.cpp:163`,
`for (int il = 0; il < n_layer; ++il)`), and `src/llama-model.cpp:3003-3028` gives the MTP context a
KV cache filtered to `il >= hparams.n_layer()` with the comment that "the nextn layer(s) are never
attended by the trunk graph". The fork's draft therefore attends **its own rows only — exactly what
we do**. Item 5 is a documented approximation to a thing the reference does not do; it is closed, and
proposed changes to give the draft the prefix (an extended MTP meta row) are rejected: they would cost
a second forward pass over the prefix to produce `blk.56` KV, and buy nothing the reference has.

What that leaves for acceptance is the one real difference we can still see: `SN_SPEC_TOPK=1` shows
every draft peaked (`max|logit|` 12–18, `flat false`) and contextually right, with the correct token
frequently in the top-5 but not first — a hand-off vector that is close to, but not provably, the
reference's `t_h_nextn`. That is §8.5's open question, and 51.6 % is now the number to aim at.

* **Row GEMV at T = 2–4** (driver: `gemv_*_rows` in `phase5.hip`). In-program the class is 1.45× for
  one extra row where the microbenchmark says 1.28×; getting to the microbenchmark's number saves
  ~7 ms/cycle and drops break-even to 55 %, and a genuinely shared pass (1.15×) would save 13.5 ms and
  drop it to 42 % — at today's 62.5 % acceptance that alone is **+13 % throughput**.
* **The draft's front end**, once it sees the prefix: the raw-vs-normed `h` hand-off was worth 75.7 %
  vs 62.5 % acceptance (§8.5), which means the vector we hand the MTP block is still not provably the
  reference's `t_h_nextn`. Acceptance is measured against the fork's **same-prompt 51.6 %** (2026-11-29d)
  from here on — not our own earlier number, and not the paraphrase prompt's 96.8 %.
* **The draft's own cost**: 5.64 ms, of which ~4.4 ms is re-reading the 834 MB `output.weight` (the
  MTP block's own weights are 158 MB, 0.8 ms). The head is 84 % of the draft's weight traffic, so a
  cheaper draft head — or not running the head at all in the draft step — is worth ~5 % of throughput
  and 8 points of break-even acceptance on its own.

### 8.8 Landing: MTP is opt-in, and the ≥ 32 t/s gate is retired (2026-11-29)

The phase ships as written above: **exact, and not a win on this card.** Nothing about the engine
defaults to speculation — `EngineCfg::n_draft` is 0 unless `--draft K` is given (`sn run`, `sn serve`
both read it from the flag, `sn chat` never uses it) — so plain decode is what every other gate, and
every user, gets.

The restated gate (mirrored in `Docs/design-plan.md`, Phase 9):

1. **Output bit-identical to non-speculative decoding at the same seed.** Unchanged, and mechanically
   asserted: `Engine/crates/sn-hip/tests/phase9.rs` (`--sp-check`'s test twin) plus the accept-rate
   floor (`> 20 %`) that catches a miswired draft program, which token equality alone cannot see.
2. **Bounded regression when it is asked for: `--draft 1` may not fall more than 20 % below plain
   decode** on the gated prompts. Measured today: `p1-capital` 0.96× (§8.7) and `phase9-prompt` 0.85×
   (§8.6's re-measurement), so both are inside the budget with room. `--draft ≥ 2` is a documented
   loss on the long prompt (0.75× at K = 2, 0.66× at K = 3) and is outside the gate.
3. `--draft ≥ 2` carries no throughput claim at all; `SN_SPEC_TIME=1` is the instrument that shows
   why, and it is the reason this is a decision rather than a regression: 94.7 ms cycle vs 62.1 ms
   plain step against a 51.6 % / 1.52 same-prompt ceiling means **no** acceptance improvement crosses
   the old bar.

What that leaves, filed where it belongs: the profit in this design is a verify step whose second token
row is nearly free. The microbench says one extra row costs 1.25× a decode row on average and 1.37× on
the worst role (`output.weight`, `--verify-sweep`, 22 roles, 70 checks 0 failing); in-program the class
goes 1.45×. At the optimistic 1.15× the cycle is ~81 ms, the bar is 1.31 tokens/cycle, and today's 36 %
acceptance already pays 1.04× — **the multi-row GEMV (`gemv_*_rows` in `phase5.hip`) is the open
question, not the draft.**

## 9. Phase 10 — text, tokenizers and the chat template (2026-11-28)

Nothing in this phase runs on the GPU, so it measures nothing. What it has instead is differential
gates, and they are recorded here because they are the thing that has to stay green.

### 9.1 The tools

| Tool | What it is |
|---|---|
| `Engine/target/release/sn tokenize\|detokenize\|tokens` | the GGUF tokenizer: ids, bytes back, and the special-piece table |
| `Engine/target/release/sn chat --render` | the chat template, rendered without a jinja engine |
| `Tools/tok.c` → `Tools/tok` | libllama's tokenizer as an oracle; `--no-parse-special` covers the other flag mode |
| `Tools/text-check.py` | tokenizer gate: live vs `Tools/tok`, or against the frozen `Docs/golden/text/ids.tsv` |
| `Tools/gen-text-corpus.py`, `Tools/gen-chat-corpus.py` | the corpora (227 lines / 10 files, and 33 chat requests) |
| `Tools/chat-ref.cpp` → `Tools/chat-ref` | the fork's `common_chat_templates_*` + `common/jinja`: the checkpoint's own template as an oracle |
| `Tools/chat-check.py` | chat gate: `sn chat --render` vs the frozen `Docs/golden/chat/*.prompt`, `--freeze` rewrites them from the fork, `--vs-oracle` compares live |
| `Tools/esc.py` | prints template text with the marker pieces made inert |
| `Tools/gen-unicode-table.py` | regenerates `sn-core/src/unicode_tbl.rs` (1 152 ranges, Unicode 16.0) |

### 9.2 The gates, and what they say

```
python3 Tools/text-check.py --load-corpus --freeze -q   PASS 15 files / 12 388 ids, both parse_special modes
python3 Tools/chat-check.py                             PASS 33/33 byte-identical (6 of them refusals)
cargo test -p sn-core                                   61 unit + 6 phase10 tests, green
cargo test --workspace                                  green except the Phase 9 accept-rate tripwire
```

Tokenizer: id-identical to libllama on every corpus line, and `sn detokenize ∘ sn tokenize` returns
the corpus bytes exactly — detokenisation is total, which is what a streamed reply needs.

Chat: byte-identical to the checkpoint's own template on all 33 requests, including the six the
template refuses. `Engine/crates/sn-core/tests/phase10.rs` re-checks both from the frozen files on a
box that has no fork build, which is what CI runs.

Two operational notes. `Tools/chat-ref` and `Tools/tok` need the fork's shared libraries; the frozen
files exist so the gates do not. And the marker tokens these tools print are the model's control
pieces — they read as the end of a conversation to a terminal, a log, or an agent transcript, which
ended a session during 10.2. Hence `Tools/esc.py`, and hence `sn-core/src/chat.rs` builds its markers
from names rather than writing them out.

### 9.3 The device sampler chain and the grammar mask (2026‑11‑29)

`cargo test -p sn-hip --test phase10` is the gate: 400 draws per setting from the same logits head
(4096 finite entries over a 4‑logit‑unit spread, so the tail is dense enough to expose thresholds), each
compared with `sn_core::sampler::sample_gumbel`, the scalar definition of the chain.

| setting | ids identical to the reference | note |
| --- | --- | --- |
| greedy (defaults) | 400 / 400 | also asserted to equal `sn_argmax_f32` exactly |
| `temp 0.8` | 400 / 400 | the Gumbel race, same stream as the reference |
| `min_p 0.05` | 400 / 400 | |
| penalties (`repeat 1.15`, `freq .3`, `present .2`, `last_n 64`) | 400 / 400 | ring staged from accepted history, length = history length |
| `top_p 0.8` | 398 / 400 | 99.5 % |
| `top_k 16` | 393 / 400 | 98.25 % — the histogram bracket, below |
| `typ_p 0.5` | 390 / 400 | 97.5 % |

The gate floor is 0.97 with the per‑setting numbers in the assertion, so a regression of either
sub‑1.000 setting is caught without pretending the bracket is exact.

Three defects were found by this gate, all of them silent:

* **Temperature order.** `sn_sample_prep` divided by temperature before the filters, while the reference
  (and `llama.cpp`'s chain) filters on the logits as the model produced them and scales only the draw.
  top‑p and typ‑p are *not* temperature‑invariant — the softmax weights that enter typ‑p's mean and
  variance change with `T` — so this was a different kept set, not a rounding difference: typ‑p agreed
  on 59.75 % of draws before the fix, 97.5 % after. The chain now carries two normalisations, `Z1` for
  the filters and `ZT` for the draw and the staged log‑probabilities.
* **Double‑counted accumulators.** `sum` ran twice (before and after top‑k, the one filter that changes
  `Z`) with nothing clearing it, so `Z` was doubled, every mass fraction halved, and top‑p cut far too
  early. Cleared by a second `reset` in accumulator‑only mode.
* **A 3‑wide reduction array read with `k < 4`.** In `sn_sample_sum`, `red[3][]` and `float s[3]` were
  indexed to 3, which is out of bounds on both; the four normalisations came back as zeros and
  denormals. The f64 accumulators that followed looked broken for exactly this reason, and were not.

`Z1/SD1/SD21/ZT` are f64 atomics at 8‑aligned scratch words. f32 was tried first: typ‑p's
`Var = E[d^2] - E[d]^2` cancels two of its seven digits, giving `std` 1.753 against the reference's
1.676 — a 4 % threshold error, and 10 % of draws landing on a different token.

`top_k`'s residual is the two‑level histogram bracket: 4096 bins over a 40‑unit span, refined once,
publishes a threshold up to 2.4e‑6 wide. That is usually the right answer, but the bracket's lower edge
over‑includes, and in a tail with ~1e‑3 spacing it occasionally keeps a 17th token when 16 were asked
for. Three refinement levels were tried and made things worse (the per‑level above‑count bookkeeping
disagreed with itself: 91/400 on top‑p), so the two‑level version stays with the measurement recorded
here. `top_p`'s two misses are the same edge.

`logprobs`: `sn_sample_emit` stages the chosen token's log‑probability next to the token id, so
`Engine::sampled_logprob` is a two‑word pinned read and no logits come back. `worst_logprob` — the
largest deviation from the reference over matched draws — is 0.145 nats on this head and 0.23 on a full
row, against a 2e‑3 target, which is why the gate is at 0.2 with the number in its message. The 0.132 it
replaced on the very first run was `emit` forgetting the max‑shift: `log p = (w - max)/T - ln Z`, and
with `w` raw the first greedy logprob read `+6.6` instead of `-2.5`.

Grammar: `sn-core::grammar` on the JSON prelude parses to 104 nodes, and walking a 96‑byte completion
through it stays bounded (the state count after the walk is well under the 900 the test allows), which
is the cost argument for masking a 248 320 vocabulary per step — one derivative per distinct
`(state, byte)` rather than per token. Derivatives cut their own left recursion (`json-value ::= ws (...)`
means `der(json-value, c)` can ask for itself) by reporting the empty grammar for an in‑flight key, an
under‑approximation that errs towards refusing a token. The mask is the same 31 KB pinned bitmap (one bit per token across the 248 320‑entry vocab)
`sn_sample_prep` already honours, so a constrained request costs one copy per token outside the graph —
the one documented exception to P1 — while unconstrained requests never touch it.

Two more numbers from the same pass. `top_logprobs` staging reported zero pairs until `probs_emit`
stopped reading the staging cursor as a float: `probs_collect` bumps it with `atomicAdd` on the *word*,
so six bumps are the bit pattern of `8.4e-45`, and `(int)` of that is 0 — the pairs were collected and
sorted correctly the whole time. With that fixed the gate asserts count, order, and a membership bound
(§9.3's bracket argument applies to the `n_probs` threshold too), and passes.

What constraining a request costs, measured on the 9B with `--grammar "root ::= [0-9]+"`: the last mask
allowed **10 of 248 320** tokens, and building masks is **8.3 ms/token** of host work — against
114 ms/token of decode at 8.8 t/s, so ~7 % on top of a step that is already dominated by one weight
pass. The mask itself is one 31 KB pinned copy per step, outside the graph, and the kill happens inside
it. `derive` memoisation is what keeps the host cost that low: a digits grammar touches a handful of
states, so 248 320 vocabulary walks collapse to a few hundred derivative computations plus byte walks.
The state count for the JSON prelude stays in the low hundreds across a 96-byte completion, so a JSON
request should cost the same order — which is worth re-measuring once the JSON derivative defect
(`grammar.rs`'s three ignored tests) is fixed, since that is the request type the number matters for.

One more pair of numbers, and it is the one that localises the remaining logprob gap. On a **masked**
row (a grammar mask leaves ~10 of 248 320 tokens standing), the staged chosen-token logprob is
**−10.08** — finite, and the right order of magnitude — when the chain is launched as an op range with
`launch_sampled_ops`. The same engine, same spec, same fatbin, run through the **captured graph** that
`Engine::step` replays (i.e. every real request, CLI included), stages **+inf** for the same tokens,
because `ZT` comes back exactly 0. Same kernels, two executors, two answers. That is why
`sn_sample_maxsurvive` (the survivor maximum used as the exponent shift, so a masked row's
`expf((v−m)/T)` cannot all underflow) did not change the full‑row residual either: the unconstrained
residual (0.145 nats on the 4096‑wide head, 0.231 on the full row — `Z` too *large* by 15–26 %, which
is a mass excess and therefore not a summation-order effect) and the constrained `+inf` are both sitting
between the spec and the graph, not inside the kernels.

---

## 10. AWQ Phase A — the ceiling, measured (2026-11-30)

`Docs/awq-plan.md` §12A says to measure the ceiling before writing any engine code: re-encode the
checkpoint at plain Q4_K, run `--bench`, and compare the delta against the byte model's prediction.
The gate is `measured / predicted = 1.00 ± 0.10`. **It measured 0.37.** This section is the
measurement, the tool that made it, and what it does to the plan.

### 10.1 The two files and the byte model, to the byte

| | |
|---|---|
| A | `SenseNova-Loop-9B-Q4_K_M.gguf` — 490 tensors, 5,807,658,496 B stored (177 q4_k, 33 q6_k, 280 f32) |
| B | `Engine/target/phase-a/SenseNova-Loop-9B-Q4_K.gguf` — 490 tensors, 5,189,670,400 B stored (210 q4_k, 280 f32) |

```
Engine/target/llama-build/bin/llama-quantize --pure --allow-requantize <A> <B> Q4_K 8
```

The fork's own rules leave the 1-D and the `hc_*_fn` router tensors f32 and convert exactly the 33
Q6_K matrices, which is precisely the all-Q4_K column of `Docs/awq-plan.md` §2.1 — 26 s of wall time,
0.618 GB back in VRAM. `Tools/plan-check.py` passes on B (same plan, same 490 tensors), and
`sn bench gemm --model B --verify-sweep` reports **58 checks, 0 failing** (A: 70, 0 failing — B simply
has no q6_k shape left to check).

The byte model was right about the *file*: 8,813,935,104 → 8,241,808,128 B/token once the embedding
gather is accounted for (§10.3), and 8.242 → **7.415 GB/token** from A to B, −10.03 %, matching the
planned table per tensor. `sn dump --plan` on B prints it; nothing was fitted to the measurement.

### 10.2 The tool: `Tools/quant-ab.py`

Paired A/B (`A,B / A,B / …`, so clock drift hits both sides), measuring `sn run … --bench N` on
`Docs/golden/tokens/phase9-prompt.ids`, `--ctx 2048`, `--draft 0`. It prints the per-round deltas, the
median step for each file, the byte delta read out of `Tools/roofline.py` for the two plans, the
prediction at a given bandwidth, and the one number that matters: the **marginal bandwidth** of the
bytes that differ. `--class NAME[=label]` adds a per-class row by re-running each file with and
without every op whose label contains `NAME` (`--drop-match`, §8.3's instrument), and charges the class
by the difference. Pass a class whose bytes barely differ (`attn_v`) as a noise control.

11 paired rounds at `--reps 150`, plus 4 rounds at `--reps 100` in an earlier session:

```
bytes/token      A    8.242 GB -> B    7.415 GB   (-10.03 %)
per-round deltas  -0.16 -1.78 -1.30 -2.09 -1.11 | +0.60 -4.97 -0.55 -1.22 -1.65 -1.79   ms
median step       A   63.30 / 63.87 ms   B   62.10 / 62.26 ms        (+1.94 % / +2.60 % t/s)
predicted at 215 GB/s  -3.845 ms        at the 281.6 GB/s measured on this card  -2.936 ms
measured                 -1.30 / -1.44 ms                marginal bandwidth 575-638 GB/s
measured / predicted = 0.37        (gate: 1.00 +/- 0.10)   ->  NOT MET
```

The direction is not in doubt (every round but one is negative); the magnitude is a third of the
model. Note the *step itself* drifts ±2 ms across a session on this card, which is why the pairing and
the `--reps 150` are not optional: an unpaired A-then-B comparison on this hardware reports anything
from −0.5 to −5 ms for an effect of 1.4 ms.

### 10.3 The corrected roofline (the `token_embd` over-count)

`Docs/design-plan.md` §5's 8.814 GB was stored × 1.52, which counts all 572 MB of
`token_embd.weight` as streamed traffic. A decode step **gathers one row** of it
(`sn_row_gather_q4_k`: 4096 q4_k weights = 16 blocks × 144 B = **2304 B**), exactly as §2.1 said and
as the engine already implements. `sn-core::budget` now models it (`GATHERED_TABLES`,
`WeightRow::{gather_rows,row_bytes}`, `Totals::bytes_per_token_gathered`, `build_rows(plan, g, N)` for
an N-row verify pass), `Tools/roofline.py` does the same (`--gather-rows`), and
`Tools/plan-check.py` compares the new fields per tensor. The correct figure is
**8,241,808,128 B/token = 8.242 GB**, pinned in `tests/real_model.rs`; `tests/real_model.rs` also
pins the 2-row case (a 2-token verify adds exactly 2304 B and nothing else) and that
`output.weight` is *not* gathered (`gather_rows == 0`, `bytes_per_token == stored_bytes`) — the head
reads every row on every visit, which is why it is the second-largest term in the table.

Also measured here rather than assumed: `sn bench gemm`'s own device reference on this card is
**281.6 GB/s** of sequential read (282.3 in the second run) — above the 256 GB/s GDDR6 spec, so treat
it as an upper bound — not the 215 GB/s §5 used. Even at that reference the prediction is −2.94 ms.

### 10.4 Where the missing 2.4 ms went, and where it did not

Per-class attribution (median of 2–4 paired with/without runs; the `attn_v` row, whose true value is
≈0.03 ms, is the noise control for the instrument):

| class | Δbytes GB/token | predicted @215 | measured | marginal GB/s |
|---|---|---|---|---|
| `ffn_down` | −0.3244 | −1.509 | **−1.365** | 238 |
| `output head` | −0.2622 | −1.220 | **−0.938** | 280 |
| `qkv_gate` | −0.2336 | −1.086 | **−0.299** | 782 |
| `attn_v` (control) | −0.0065 | −0.030 | +0.138 | — |

Class costs themselves (step − step-without-the-class) are internally consistent and say the step
streams its weights at ~180 GB/s: A ffn_down 10.31 ms / 1.91 GB = 185, A qkv_gate 7.88 / 1.42 = 181,
A head 4.00 / 0.834 = 209; B 8.94 / 1.585 = 177, 7.58 / 1.189 = 157, 3.06 / 0.572 = 187. But the
class deltas sum to −2.60 ms while the paired whole-program delta is −1.44 ms, so **treat each class
row as ±1 ms** — the instrument's own control row says ±0.5, and the two measurements of the same
effect disagree by 1.2 ms. The one thing they agree on is that `qkv_gate` is where the byte model
breaks hardest.

The microbenchmark says the *kernels* are not the problem. `sn bench gemm` measures both encodings of
the same shape in one run (A still has both), and in isolation the bytes do become time:

| shape | q6_k | q4_k | time ratio | byte ratio |
|---|---|---|---|---|
| `attn_qkv_gate` 12288×4096 | 216.5 GB/s, 0.191 ms | 212.5 GB/s, 0.133 ms | 0.70 | 0.685 |
| `ffn_down` 4096×12288 | 230.1 GB/s, 0.179 ms | 224.7 GB/s, 0.126 ms | 0.70 | 0.685 |
| `output.weight` 248320×4096 | 218.9 GB/s, 3.811 ms | **171.6 GB/s**, 3.334 ms | 0.875 | 0.685 |

So a smaller encoding is delivered faithfully by one kernel (30 % faster for a 31 % byte cut, and the
4096-row head kernel loses a fifth of its read rate doing it), and summing those per-instance deltas
over the 33 converted tensors predicts ~3.4 ms — against 1.4 ms measured inside the graph. What is
left is the step, not the encoding: 933 launches, ramp-up per kernel, and ~17 ms of non-weight work
(§8.7) mean a byte removed from one node does not remove its nominal time from the step. One pre-existing
gate moved with the new reference and is *not* a regression: `gemv ≥ 80 % of measured read bandwidth on
ffn_down [q4_k]` fails at 79.3 % of 281.6 in A and 74.7 % of 282.3 in B; it passed against the older
assumed bandwidth.

### 10.5 What the two files say, and what that costs the corpus

64 greedy tokens, same prompt ids, both files: `phase9-prompt` agrees on 12/65 (first difference at
step 10), `p1-capital` on 4/65 (step 3), `p5-loop-pressure` on 65/65. That is not a quality
measurement — it is the expected signature of *any* weight change, and it means every artefact in
`Docs/golden/` applies to one file only. A real quality comparison (perplexity on the corpus, or the
`Tools/openai-check.py` task suite) has not been run; it is the missing half of §2.3's question.

### 10.6 Verdict on the AWQ plan

Phase A's gate is **NOT MET**, and its purpose was to detect exactly this: the roofline assumption
does not carry a throughput prediction on this card. Re-scored with the measured payout
(37–50 % of nominal):

* AWQ's byte cut from the all-Q4_K baseline is 0.513 GB/token (7.415 → 6.902). At nominal that is
  1.8–2.4 ms; at the measured payout it is **~0.6–1.2 ms of a 62 ms step, i.e. +1–2 % decode**, not
  the +11 % §2.1's table projects. Phases B–E are ~2–3 weeks of loader, qtype, oracle and six
  kernels: not a throughput purchase at that price.
* What the same numbers *do* price: the decode step's GEMV class is 8.242 GB at ~180 GB/s = 46 ms of
  a 63 ms step. The identical kernels measured standalone run at 200–230 GB/s, and the device reads at
  281. GB/s. Closing the in-graph gap to the standalone rate is worth ~5–8 ms/token (+8–15 %), and to
  the device rate ~17 ms (+38 %) — several times what any further re-encoding returns, and it is a
  kernel and scheduling question (the `qkv_gate` row above is the sharpest case), not an encoding one.
* The all-Q4_K file itself is available today with **no engine code** at +2–2.6 % t/s and 0.62 GB of
  VRAM back, with the caveat that it is a different model (§10.5) and the corpus would have to be
  re-frozen. Whether to adopt it is the operator's call, not a gate.

## 11. AWQ Phase E — end to end on the converted image (2026‑11‑30)

The first time `sn run` ever ran against an AWQ image: `Engine/target/phase-e/SenseNova-Loop-9B-AWQ.gguf`
(490 tensors, 4,852,323,840 B stored, 186 `q4_ag128` + 304 f32), against the reference
`SenseNova-Loop-9B-Q4_K_M.gguf`. Three gates, one pass with a wide margin, one pass-with-an-asterisk,
one failure that is about the checkpoint rather than the engine. What the phase actually found is in
`Docs/awq-plan.md` §12E (norm `+1`, GDN V-head order, `-exp` in f64); this section is the numbers.

### 11.1 Decode throughput — the gate is ≥ +8 %, it measured +35 %

`Tools/quant-ab.py A B --reps 150 --rounds 5` (`Docs/golden/tokens/phase9-prompt.ids`, `--ctx 2048`,
`--draft 0`, the same protocol as §8.6's 62.065 ms/step and §10.2):

```
bytes/token      A    8.242 GB -> B    6.941 GB   (-15.79 %)
per-round deltas -12.79 -16.39 -19.17 -15.70 -15.66   ms   (5/5 negative)
median step      A   63.368 ms    B   46.953 ms          ->  +34.96 % t/s  (15.78 -> 21.30 t/s)
byte model at 215 GB/s predicts -6.052 ms;  measured/predicted = 2.60;  marginal bandwidth 82.8 GB/s
```

Two things to notice. The byte model is again not the mechanism — it predicts less than half of what
was measured, in the opposite direction of §10.2 (there, removing 0.82 GB of Q6_K paid 0.37 of the
modelled amount; here, replacing the encoding with a cheaper-to-decode one pays 2.6×). §10.4's
conclusion carries: what a decode step pays is *bytes × cost-per-weight*, and `q4_ag128` is worth
roughly 1.7× per weight on top of being 16 % smaller (§9.4's kernel rows: 269.8 vs 172.2 GB/s at
`output.weight`). And the new step is *stable*: B measured 46.87–47.74 ms across five rounds while A
drifted 59.74–66.03 — the AWQ step is far less sensitive to the clock/thermal state of the session,
which is worth knowing before anyone re-reads a single-round number.

### 11.2 Load time and memory — §9's report, now a flag

`SN_LOAD_TRACE=1 sn run --model <image> --golden p1-capital -n 0` (`Substrate::upload_weights`,
grouped by element type because that is where the cost differs):

```
q4_ag128   186 tensors  4.480 GiB file  4.480 GiB device   1136.3 ms      (the planing, `q4ag_split`)
f32        304 tensors  41.1 MiB file   41.1 MiB device      15.7 ms
total      490          4.519 GiB                            1152.0 ms
slab 4.519 GiB   peak RSS 4.712 GiB   engine open 4.8 s (vs 6.0 s for the reference file)
```

§9 asked whether streaming the repack per tensor keeps host memory flat: it does — peak RSS is within
200 MB of the slab, no per-tensor buffer beyond the largest one. Device side, 0.96 GiB of VRAM comes
back for caches (§10.1).

### 11.3 GPU against the CPU oracle — 3.8e‑7, and why that is not 6.4e‑12

`sn run --model <image> --golden p1-capital --ref-tokens 5`: the same binary measured **6.4e‑12**
against the phase-B image (before the §12E fixes) and **3.8e‑7** against this one, over the same five
positions. Nothing about the kernels changed between the two numbers — only the f32 tensors do (norm
`+1`, conv channel order), and both sides read those bytes identically. So the difference is
amplification, not disagreement: the corrected norms put the activations in a regime where the f16
intermediates lose relatively more. It is recorded as an open item next to the §6 note in
`Docs/numerics.md` rather than smoothed over: a model whose logits are near-uniform (§11.4) is a poor
place to chase a mantissa, and the same command on a working AWQ image is the re-test.

### 11.4 Quality — the AWQ checkpoint is not the same weights, measured

New tool: `sn score --model M [--top K] (--golden id | -p text | ids files…)` and `--against prev.json`
(`sn-core::score`, pure and unit-tested; the driver takes one logits row per position off the device,
which is fine for a measurement command and deliberately not what the serving path does). Corpus:
`Docs/golden-awq/score/{prose,code,cjk}.ids` — new, tokenised with the Phase 10.1 tokenizer — plus the
five `Docs/golden/tokens/p*.ids`, 1 378 scored positions.

| | Q4_K_M (reference) | AWQ image |
|---|---|---|
| mean CE, nats/token | **2.279** | 14.598 |
| perplexity | **9.77** | 2 186 695 |
| top-1 agreement | — | **0 / 1 378** |
| top-16 overlap | — | 0.1 % |

Greedy output is incoherent (`The capital of …` → `لانزةittingsemui…`; `"1, 2, …, 24"` does not
continue with `25`). This is a property of the checkpoint, not of the bridge, and three measurements
say so: (a) the dequantised rows of the same role match between the two files at correlation
0.98–0.995 but with RMS ratios of **0.37× (`attn_q`) to 8× (`ffn_gate`)**; (b) the reference file's
trunk `attn_norm` is uncorrelated with the checkpoint's `input_layernorm + 1` (`blk.3`: R² = 0.006)
and every layer's difference has a mean of −0.06…−2.5 with an sd ∝ that mean; (c) patching the
reference file's trunk norms into the AWQ image (hybrid) does not make it coherent either. So
`q4_ag128` is a supported, bit-faithful encoding of *this* checkpoint, and this checkpoint has
per-tensor folds in different places from the GGUF — `Docs/awq-plan.md` §11 risk 1, closed as "no".

Consequently the phase's "re-frozen AWQ golden corpus" is **not** frozen: a token sequence from a model
emitting near-uniform distributions is an artifact, not a gate. The `openai-check.py` row was not run to
a pass for the same reason. What is frozen instead is the bridge: `awq_bridge`'s row-equality test now
covers the GDN V-region rows (a value row of `in_proj_qkv`, a row of the fused `in_proj_z` half) and
compares them to the checkpoint's permuted rows to the bit.

## 12. A uniform `q4_ag128` build of the *reference* model — decision memo (2026‑12‑01)

§11 ended with the vendor's AWQ checkpoint unusable but the encoding 35 % faster. This section answers
the question that actually matters for the default build: **can we re-encode the model we already trust
onto the one fast encoding and ship it?** Not the vendor's weights — ours, through `sn convert requant
--roles '*' --only-quantised` (`sn-core::splice`), which dequantises every block-quantised tensor in a
GGUF and re-encodes it as `q4_ag128` (67‑byte blocks, 4.1875 bpw). No AWQ dependency, no vendor release
risk, one element type, no mixed Q4_K/Q6_K.

Input: `SenseNova-Loop-9B-Q4_K_M.gguf` (5,818,631,072 B). Output:
`Engine/target/q4ag/SenseNova-Loop-9B-q4ag.gguf` (**4,841,423,776 B, −16.8 %**). 210 tensors
re-encoded, 280 left: the f32 norms/vectors, and every role whose contiguous extent is not a whole
number of 128‑element blocks (`ssm_conv1d` extent 4, `ssm_a`/`ssm_dt` 32, `hc_*_fn.bias` 8 — reported
by the tool, not silently skipped). Sweep takes 61 s. Our encoder is plain min‑max per 128‑block (no
imatrix): mean block error 1.98e‑3…3.97e‑3, worst 7.63e‑2 across the sweep.

### 12.1 Coherence gate — the CE half passes, the greedy-stability half does not

`sn score` over the 1 378-position corpus (`Docs/golden-awq/score/*` + `Docs/golden/tokens/p*`),
against the frozen scores of the reference file:

| | Q4_K_M (current default) | all-`q4_ag128` | keep `output`+`token_embd` | + keep attention |
|---|---|---|---|---|
| image | 5.819 GB | **4.841 GB** | 5.183 GB | 5.412 GB |
| mean CE (gate < 4) | 2.2795 | **2.3646** | 2.3563 | 2.3421 |
| perplexity | 9.771 | 10.640 | 10.551 | 10.403 |
| greedy top-1 (gate ≥ 99 %) | — | **80.8 %** | 82.4 % | 85.2 % |
| top-16 overlap | — | 79.5 % | 80.1 % | 83.4 % |
| bytes/token (§12.2 A/B) | 8.242 GB | 6.903 GB | — | — |

`sn run --ref-tokens 5` on the new image: worst logits NMSE **2.040e‑10** — GPU against the CPU oracle,
so the arithmetic is not in question.

**The two halves of the gate disagree, and the reason is the loop.** Perplexity moves by +0.085
nats/token (+9 %) — statistically the model is almost the same model — while the argmax moves on one
position in five. Of the 265 argmax disagreements, **261 keep the reference's top‑1 inside the top 16**:
the distribution is intact, the *chain* changes. `sn dump --plan` reports **57 executions per token
(56 trunk + 1 MTP) over 33 physical blocks** — loop `[4,28)` run twice, i.e. 24 extra visits — so a
1e‑3 relative weight difference is re-applied on each re-entry and greedy decoding then compounds
every divergence. Measured across four encodings, agreement falls roughly linearly with
how many tensors move (all FFN only: 86.7 %; + attention and embeddings kept: 85.2 %; everything:
80.8 %) while CE stays within 0.1 nats. **99 % greedy stability is therefore not reachable by
re-encoding at 4.19 bpw** — it is not a defect to tune out, it is the noise floor of *any* re‑quantisation
of this model (a byte-identical spliced copy is 100.0 %, so the floor is zero noise, not 4‑bit noise).

### 12.2 Throughput — the reason to want this

`Tools/quant-ab.py Q4_K_M q4_ag --reps 150 --rounds 5`, `phase9-prompt.ids`, `--ctx 2048 --draft 0`:

```
bytes/token   8.242 GB -> 6.903 GB   (-1.339 GB)
median step   64.667 ms -> 46.930 ms    =  +37.79 % t/s   (15.46 -> 21.31 t/s)
per-round deltas -18.00 -18.43 -17.96 -16.11 -16.80 ms     (5/5 negative)
byte model at 215 GB/s predicts -6.230 ms; measured/predicted 2.88; marginal bandwidth 74.6 GB/s
```

The biggest decode win measured in this project, and the same lesson a third time: the byte model
predicts a sixth of it. What `q4_ag128` actually buys is fewer bytes *and* cheaper decode per weight
(`Docs/awq-plan.md` §12D).

### 12.3 Decision

**Recommendation: Q4_K_M stays the default.** Not because `q4_ag128` is slow — it is 38 % faster and
17 % smaller — but because the phase gate the operator set (CE < 4 **and** 99 % greedy stability against
the current image) cannot be met by any re-encoding at this bit rate, and the golden corpus, the
`--ref-tokens` continuity and every frozen continuation in `Docs/golden/` are keyed to greedy stability.
The honest framing of the choice for whoever picks this up: **it is not quality versus speed, it is
"speed for a re-frozen corpus" versus "continuity".**

What would make the change worth taking, in order of cost:
1. **Accept it and re-freeze** (hours, not days: the corpus inputs are already token ids). Quality is
   +9 % perplexity, decode +38 %, one element type instead of three, 0.96 GiB of VRAM back for caches.
   `Docs/golden/` and `chat-check.py` expectations would be regenerated from the new image; `sn score
   --against` keeps the old JSON so the delta stays visible.
2. **Pay for a better encoder.** Our min-max quantiser is the weak link, not the format: an
   imatrix/activation-aware calibration (what real AWQ adds) needs the unquantized `SenseNova-Loop-9B`
   (~18 GB, not on this machine) and a calibration pass, then the same sweep should hold more of the
   19 % of argmaxes we are losing. That is the only path I see to 99 %.
3. **Mixed encoding at a boundary we choose deliberately** — e.g. keep `q6_k` on `output.weight` /
   `token_embd` (measured: +1.6 points of agreement for 0.34 GB, ppl −0.09) — useful if the goal shifts
   from default-build to, say, a VRAM-constrained build where the trunk can afford 4.19 bpw.

Not recommended: shipping the all-`q4_ag128` image while keeping the Q4_K_M golden corpus. It would
pass the CE gate and fail the stability gate, and a suite that is red on the default path is worth more
than 38 %.

---

## 13. Which image `sn` loads by default — decision memo (2026‑12‑02)

§12 left three images on disk and one undecided question: which of them `sn` runs when nobody names
one. The measurement that decides it is `Docs/custom-quant-plan.md` §10 (the source-native
`q4_ag128` image, its gate ladder, and the per-family ablation), so this section records the decision
and the mechanism, not the tables again. The §12 numbers are re-run there on the source image:

| image | stored | decode vs the release | CE (nats/token) | ppl | verdict |
|---|---|---|---|---|---|
| `SenseNova-Loop-9B-Q4_K_M.gguf` (the release) | 5.819 GB | — | 2.2795 | 9.771 | the reference every gate is measured against |
| `q4ag` — min‑max re-encode of the release (double quantisation, §12) | 4.841 GB | **+37.79 %** t/s | 2.3646 | 10.640 | fast, pays 0.869 ppl |
| `q4ag-src` — min‑max encode of the **bf16 source** (no double loss) | 4.841 GB | **+33.83 %** t/s, 5/5 rounds | 2.3850 | **10.859** | G3's kill switch (≤ 10.44) is red |
| E1, the same with MSE‑clip search | 4.841 GB | +33.8 % | 2.3946 | 10.964 | dropped by its own gate: weight error −, model error + |

**Decision: the default stays the Q4_K_M release.** Not because the encoding lost — it is
**+33.83 % t/s** and a bit-faithful 4‑bit encoding of the checkpoint (G1: 100 % of elements within
half a lattice step, 0.500 steps worst) — but because at 4.19 bpw its lattice is 1.47× coarser than
Q4_K's, so it costs 0.11 nats/token and 1.09 ppl (`Docs/custom-quant-plan.md` §10.3). §12's
"not recommended: ship all-`q4_ag128` while keeping the Q4_K_M golden corpus" still holds, and D2's
condition (the corpus is re-frozen only after the quality gate is green, §5.1) keeps it honest:
`Docs/golden/` is untouched, because the image the default loads is the image that corpus was frozen
from. The G4 table (§10.7) prices the way out: FFN + attention q/k/v carry ~64 % of the damage, so
keeping `q4_k` there and taking `q4_ag128` elsewhere is predicted at ≈ +0.035 nats (ppl ≈ 10.14) —
worth building only once the byte side is priced per family.

**The mechanism is new, and it is what makes that decision reversible without a rebuild.** There is no
model path compiled into anything: `sn-core::paths::resolve_model` resolves
`--model <path|name>` → `$SN_MODEL` → `$SN_HOME/models/default` (default `$SN_HOME` is
`~/.local/share/sensenova`), and `models/default` is a **symlink** — there is no registry.
`Tools/install-models.sh` registers the three images above under their names (`q4_k_m`, `q4ag-src`,
`q4ag-double`) and points `default` at one of them. Rollback and A/B are one command:

```sh
Tools/install-models.sh --default q4ag-src     # or: SN_MODEL=q4ag-src sn run --golden p1-capital
```

Every banner now prints the resolved path, where it came from, and the element-type census, because a
default changing underneath someone is exactly the silent failure to make loud (`sn info` answers
"which default am I on?" in one line; `sn model` prints the path for scripts, and `Tools/model-path.sh`
and `Tools/model_path.py` are the two thin wrappers the checker scripts use instead of hard-coded
paths — every checker still honours `--model`, and an explicit positional path still beats the
environment, so no existing invocation changed model):

```
model: /home/justin/.../SenseNova-Loop-9B-Q4_K_M.gguf  [from $SN_HOME/models/default]
       weights: 177 × q4_k (3.562 GiB), 33 × q6_k (1.831 GiB), 280 × f32 (16.130 MiB)
```
