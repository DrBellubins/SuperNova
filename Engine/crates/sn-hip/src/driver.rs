//! The Phase 6 forward driver: prefill and decode a prompt through one captured program per
//! sequence (design-plan §7 Phase 6, "the first correct GPU forward").
//!
//! What a step is, mechanically:
//!
//! 1. write the token id, the position and the sequence meta rows into pinned host memory;
//! 2. `hipGraphLaunch` the program for that sequence (one launch, no allocation, no other copy);
//! 3. read back the logits when someone asks for them.
//!
//! Prefill is the same loop over the prompt (naive, one token per replay — Phase 8 replaces it with
//! the chunked path), so the cache state after a prompt is exactly what the decode loop expects and
//! there is one code path to be correct. The program is compiled per *sequence* (different cache
//! offsets), never per *token*: the per-token values reach it through pinned memory, which is the
//! whole point of Phase 3's static program.

use sn_core::error::{Error, Result};
use sn_core::gguf::Gguf;
use sn_core::num::Rope;
use sn_core::plan::Plan;

use crate::arena::Layout;
use crate::cache::{CacheGeom, CacheLayout, KvKind, Sessions};
use crate::decode::{self, Bases, CacheArgs, Fusion, ProgramSpec, Slots};
use crate::gemm;
use crate::hip::check;
use crate::kernels::KernelRegistry;
use crate::mtp;
use crate::ops;
use crate::phase6;
use crate::prefill::{self, chunk_lengths};
use crate::program::{Graph, Program, ProgramBuilder};
use crate::sample;
use crate::{human, Substrate};

/// The fusion preset this engine runs by default: **nothing folded**.
///
/// This used to be `FUSED.without(everything except norm -> gemv)`, i.e. the pre-norm folded into
/// the GEMVs that read it. Measured on this card (`sn run --bench 30 --ctx 8192`, `Docs/bench.md`
/// §5.1), the fold is a net *loss*: it removes 112 launches and costs 10.7 ms per token, because
/// every folded GEMV re-runs the 4 096-element reduction the other one already did (42 executions x
/// 2 GEMVs), while the separate `sn_rmsnorm_f32` launches are worth ~2 ms in total. It also made
/// the forward numerically worse: `norm -> gemv` was 6.8e-3 off the Phase 2 reference at token 3
/// while the unfolded program is 6e-11 off (and the fold has to be repeated for every consumer of
/// the same normalised vector, which is how `ssm_beta_alpha` lost its norm for a day).
///
/// The fusions that pay are the ones that remove a *round trip through memory* or a latency-bound
/// launch (the GDN decode + gated norm, the conv + L2 norm, RoPE in the Q/K producer), not the ones
/// that only remove a node. Each is decided by measurement here, not by the §6 P2 list.
pub fn launchable_fusion() -> Fusion {
    let mut f = Fusion::RAW;
    // `ffn_gate` + `ffn_up` in one launch: 56 fewer nodes per token, and (measured, `sn run
    // --bench 30 --ctx 8192`: 51.69 -> 50.74 ms/token) 0.95 ms *faster*, because one launch drives
    // 24 576 rows instead of two launches driving 12 288 each - the tail waves of a launch are the
    // part that was not streaming weights. It changes no arithmetic: same rows, same order, same
    // values, and `sn gpu gemm` asserts the pair is bit-identical to the two single launches.
    f.multi_gemv = true;
    f
}

/// What to size the engine for.
#[derive(Clone, Debug)]
pub struct EngineCfg {
    /// Cached positions per sequence. Rounded up to whole cache blocks by `cache::CacheGeom`.
    pub n_ctx: usize,
    pub n_seq: usize,
    /// GDN snapshot slots per sequence (0 disables snapshots).
    pub n_snap: usize,
    pub kv: KvKind,
    /// Which §6 P2 fusions the compiled program uses. `launchable_fusion()` is the default; the
    /// stage bisect compiles `Fusion::RAW` so every intermediate of §2 is a real buffer to read.
    pub fusion: Fusion,
    /// Op *classes* to leave out of the built program. Timing a program with a class removed is the
    /// no-profiler answer to "where does a decode step go" (`sn run --drop gemv`), and it is only
    /// ever a measurement tool: a program with a class dropped computes wrong values by construction.
    pub drop_classes: Vec<String>,
    /// Drop ops whose *label* contains this text (e.g. "gemm output head", "ffn_down"). Same tool
    /// as `drop_classes` but at tensor granularity: the per-weight cost of a decode step, without a
    /// profiler.
    pub drop_match: Option<String>,
    /// Largest prefill chunk this engine can run (design-plan §7 Phase 8). It sizes the activation
    /// arena — every per-token buffer is reserved `n_chunk` times wide — so it is a VRAM decision as
    /// much as a speed one; `sn run --chunk 0` keeps the per-token prefill loop.
    pub n_chunk: usize,
    /// Phase 9: draft this many tokens ahead with the MTP block (0 = no speculative decoding).
    /// It sizes the GDN snapshot slots (one per draft boundary), the MTP block's KV region, the
    /// multi-row logits buffer and the verify program, so it is an `open`-time decision like `n_ctx`.
    pub n_draft: usize,
}

impl Default for EngineCfg {
    fn default() -> EngineCfg {
        EngineCfg {
            n_ctx: 4096,
            n_seq: 1,
            n_snap: 1,
            kv: KvKind::F16,
            fusion: launchable_fusion(),
            drop_classes: Vec::new(),
            drop_match: None,
            n_chunk: 512,
            n_draft: 0,
        }
    }
}

/// One sequence's compiled program and its captured graph.
struct SeqProgram {
    spec: ProgramSpec,
    program: Program,
    graph: Graph,
}

/// A captured prefill program for one exact chunk length (Phase 8). Chunk lengths are few — the
/// configured chunk size and the remainder of a prompt — so caching them is cheaper than making
/// every grid in the program a worst-case one and computing padding tokens.
struct PrefillProgram {
    t: usize,
    seq: usize,
    spec: ProgramSpec,
    program: Program,
    /// Captured after the first direct launch of this chunk size: the first execution of a program
    /// is also the first time the device loads that code, and a module load inside a capture is not
    /// something to find out about on a wrong-number path. So the first chunk of a new size runs
    /// directly (correct, a little slower on the host) and every later one replays a graph.
    graph: Option<Graph>,
}

pub struct Engine {
    sub: Substrate,
    reg: KernelRegistry,
    cache_layout: CacheLayout,
    slots: Slots,
    sessions: Sessions,
    seqs: Vec<SeqProgram>,
    pf: Vec<PrefillProgram>,
    vocab: usize,
    n_positions: usize,
    pub weights_len: usize,
    // What a prefill program needs in order to be compiled later, at the first chunk of that size.
    plan: Plan,
    fusion: Fusion,
    kv: KvKind,
    bases: Bases,
    arena_bytes: usize,
    wmap: std::collections::HashMap<String, (u64, String)>,
    n_chunk: usize,
    n_ctx: usize,
    // ---- Phase 10.4: the sampled program ---------------------------------------------------
    /// The sampled decode program per sequence, built the first time a request asks for anything but
    /// greedy. Kept separate from `seqs` rather than replacing it: the greedy program is what every
    /// earlier phase's number was measured with, and it has to stay reachable.
    sampled: Vec<SeqProgram>,
    /// The op range of the sampler chain inside the sampled program (`launch_sampled_ops`' world).
    sampled_range: std::ops::Range<usize>,
    // ---- Phase 9: the speculative pair ------------------------------------------------
    /// Draft length (0 = speculation is off; nothing below is built then).
    n_draft: usize,
    /// The plan's MTP execution, if the checkpoint has one.
    mtp_exec: Option<usize>,
    /// The draft program (one MTP block, `t = 1`) and the verify program (`t = n_draft + 1` with the
    /// row-GEMVs, a snapshot per boundary and a logits row per position). Both are cached exactly as
    /// prefill chunks are: per exact token count, graph captured after the first direct run.
    draft: Option<PrefillProgram>,
    verify: Vec<PrefillProgram>,
    /// The live GDN stride, asserted uniform at `open` (see `CacheLayout::gdn_live_stride`).
    gdn_stride: usize,
    /// `--drop` / `--drop-match`, kept after `open` so the *verify* program can be measured the same
    /// way the decode program is (`SN_SPEC_TIME=1 sn run --draft 1 --drop recur`). Measurement only:
    /// a program with a class dropped computes wrong values by construction.
    drop_classes: Vec<String>,
    drop_match: Option<String>,
}

impl Engine {
    /// Load the model onto the device, compile one program per sequence, capture one graph each.
    /// Everything that happens here happens exactly once per process.
    pub fn open(g: &Gguf, plan: &Plan, cfg: &EngineCfg) -> Result<Engine> {
        let mut sub = Substrate::open()?;
        let mut reg = KernelRegistry::new();
        for p in crate::bench::image_paths() {
            reg.add_image(&sub.dev, &p)?;
        }
        let n4 = ops::register_phase4(&sub.dev, &mut reg)?;
        let n5 = gemm::register_phase5(&sub.dev, &mut reg)?;
        let n6 = phase6::register_phase6(&sub.dev, &mut reg)?;
        let n8 = prefill::register_phase8(&sub.dev, &mut reg)?;
        let n9 = mtp::register_phase9(&sub.dev, &mut reg)?;
        let n10 = sample::register_phase10(&sub.dev, &mut reg)?;
        if n4 == 0 || n5 == 0 || n6 == 0 || n8 == 0 || n9 == 0 || n10 == 0 {
            return Err(Error::msg(
                "a kernel image registered nothing - run Tools/build-kernels.sh",
            ));
        }

        let weights_len = sub.upload_weights(g)?;

        // ---- the two arenas ---------------------------------------------------------------
        let mut layout = Layout::new(g.data_start, weights_len);
        let n_positions = cfg.n_ctx;
        let spec = cfg.n_draft > 0 && plan.execs.iter().any(|e| e.mtp != 0);
        if cfg.n_draft > 0 && !spec {
            // Silently turning speculation off would turn "the MTP block is not in this checkpoint"
            // into "the speculative run is slow", which is the wrong kind of signal.
            return Err(Error::msg(format!(
                "--draft {} was asked for but the plan has no MTP block (n_layer_nextn = {}, {} executions, none with mtp != 0)",
                cfg.n_draft,
                plan.hp.n_layer_nextn,
                plan.n_exec()
            )));
        }
        let n_draft = if spec { cfg.n_draft } else { 0 };
        let mut slots = Slots::reserve_t(
            &mut layout.activations,
            plan,
            n_positions,
            cfg.n_chunk.max(1),
        )?
        .0;
        if n_draft > 0 {
            // The MTP front end, and a logits row for every position the verify step covers.
            slots.reserve_spec(&mut layout.activations, plan, n_draft + 1)?;
        }
        // Phase 10.4: the sampler chain's buffers. Always reserved — about 1.1 MB, and an engine that
        // cannot sample cannot serve a request that asks for a temperature.
        slots.reserve_sampler(&mut layout.activations, plan.hp.vocab)?;
        let geom = CacheGeom::from_plan(
            plan,
            cfg.n_ctx,
            cfg.n_seq,
            cfg.n_snap.max(n_draft),
            cfg.kv,
            n_draft > 0,
        );
        let cache_layout = CacheLayout::reserve(&mut layout.caches, plan, &geom)?;
        if std::env::var_os("SN_ARENA").is_some() {
            eprint!("{}", layout.activations.report());
            eprint!("{}", layout.caches.report());
        }
        let (act_bytes, cache_bytes) = layout.freeze();
        sub.alloc_slabs(&mut layout)?;
        let _ = cache_bytes;

        // ---- the rope table ---------------------------------------------------------------
        // Built once, on the host, with the same code the Phase 2 reference uses (`num::Rope`):
        // YaRN's truncated corr dims and the half-offset pairing are settled there and measured in
        // Docs/numerics.md §3, and re-deriving them on the device is a second implementation to
        // drift. `slots.pos` selects a row of it at run time.
        let rope = Rope::new(
            plan.hp.n_rot,
            plan.hp.rope_base,
            &plan.hp.rope_sections,
            plan.hp.yarn_factor,
            plan.hp.ctx_orig,
        );
        {
            let np = plan.hp.n_rot / 2;
            let mut cos = Vec::with_capacity(n_positions * np);
            let mut sin = Vec::with_capacity(n_positions * np);
            for pos in 0..n_positions {
                let (c, s) = rope.table(pos);
                cos.extend_from_slice(&c);
                sin.extend_from_slice(&s);
            }
            let bytes: Vec<u8> = cos.iter().flat_map(|v| v.to_le_bytes()).collect();
            sub.activations()?.write(&sub.dev.api, slots.cos, &bytes)?;
            let bytes: Vec<u8> = sin.iter().flat_map(|v| v.to_le_bytes()).collect();
            sub.activations()?.write(&sub.dev.api, slots.sin, &bytes)?;
        }

        // ---- the pinned input slot --------------------------------------------------------
        let pinned_base = sub.io(prefill::pinned_bytes(cfg.n_chunk, cfg.n_seq))?;

        // Prime the pinned slot before the first launch. The warm-up and the capture below run the
        // program for real, and an all-zero pinned slot means "cache length 0", which asks the KV
        // append to write row -1 - a device fault, not an error. Any valid step will do; the caches
        // are zeroed again afterwards, so what the warm-up computed is not part of any sequence.
        {
            let mut meta = Sessions::new(cfg.n_seq, cfg.n_snap);
            for seq in 0..cfg.n_seq {
                meta.append(seq, 0)?;
            }
            let bytes = meta.meta_bytes();
            let p = sub
                .io_mut()
                .ok_or_else(|| Error::msg("no pinned slot after io()"))?;
            let b = p.as_mut_bytes();
            b[decode::PIN_POS..decode::PIN_POS + 4].copy_from_slice(&0u32.to_le_bytes());
            b[decode::PIN_TOKEN..decode::PIN_TOKEN + 4].copy_from_slice(&0u32.to_le_bytes());
            b[decode::PIN_META..decode::PIN_META + bytes.len()].copy_from_slice(&bytes);
        }

        // ---- compile + capture ------------------------------------------------------------
        // The weight resolver returns the offset **inside the device slab**, not the GGUF offset:
        // the slab stores Q6_K super-blocks padded to 224 bytes (`Substrate::upload_weights`), so
        // every tensor after the first Q6_K one has moved. Baking the GGUF offset instead is the
        // silent kind of wrong - the head reads a shifted Q6_K matrix and the logits come out NaN
        // (found the same day the repack landed, by `--ref-tokens 1`).
        let wmap = sub.weight_offsets().clone();
        // The same mapping keyed by **tensor name** as well, so a prefill program can be compiled
        // later (at the first chunk of a given length) without holding the mmap open.
        let mut names: std::collections::HashMap<String, (u64, String)> =
            std::collections::HashMap::new();
        for t in g.tensors() {
            names.insert(
                t.name.clone(),
                (
                    *wmap.get(&t.offset).unwrap_or(&t.offset),
                    sn_core::qtypes::name(t.ty).to_string(),
                ),
            );
        }
        let resolve = move |name: &str| -> Result<(u64, String)> {
            let t = g.tensor(name)?;
            Ok((
                *wmap.get(&t.offset).unwrap_or(&t.offset),
                sn_core::qtypes::name(t.ty).to_string(),
            ))
        };
        // `SN_VERIFY_WEIGHTS=1`: every name a program can ask for, checked to be the bytes the file
        // has **at the address the program will bake**. The repack moves tensors, and a name that
        // resolves to a moved-but-not-remapped offset is the silent kind of wrong: plausible garbage
        // on some rows and a NaN on others, never an error. `--draft`'s first NaN is what asked for
        // this, so the check runs over every tensor rather than the trunk's subset.
        if std::env::var_os("SN_VERIFY_WEIGHTS").is_some() {
            // 192 bytes stays inside the first super-block of every quant the model uses (a Q6_K
            // super-block is copied verbatim and then zero-padded, a Q4_K block is 144), so a prefix
            // compare is a true compare.
            const WIN: usize = 192;
            let wslab = sub.weights()?;
            let data = g.data_section();
            let api = sub.dev.api;
            let mut checked = 0usize;
            let mut bad: Vec<String> = Vec::new();
            for t in g.tensors() {
                let Some((off, _)) = names.get(&t.name) else {
                    continue;
                };
                let n = WIN.min(t.size as usize);
                let got = wslab.read(&api, *off as usize, n)?;
                // The **device** layout is not always the file layout, and this check runs against
                // the device's bytes. For Q6_K the answer is free: the slab's first 192 bytes are
                // inside the first (padded) super-block, so a prefix compare is a true compare.
                // `q4_ag128` is planed per row (`dq::q4ag_split`, AWQ phase D), which moves bytes
                // from byte 0, so the expected window is the repack of the whole file rows that
                // cover it - the check still compares the device against the file, through the one
                // function that claims the two are the same bytes.
                let plane: Vec<u8>;
                let want: &[u8] = if t.ty == sn_core::qtypes::ty::Q4_AG128 {
                    let rb = sn_core::dq::q4ag_row_bytes(t.ne[0] as usize);
                    let rows = n.div_ceil(rb).max(1);
                    let from = t.offset as usize;
                    let mut dst = vec![0u8; rows * rb];
                    sn_core::dq::q4ag_split(&data[from..from + rows * rb], t.ne[0] as usize, &mut dst)?;
                    plane = dst;
                    &plane[..n]
                } else {
                    &data[t.offset as usize..t.offset as usize + n]
                };
                checked += 1;
                if got != want {
                    let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
                    bad.push(format!(
                        "{}: gguf offset {:#x} resolved to device offset {:#x}; byte {at} differs (device {:?} vs file {:?})",
                        t.name,
                        t.offset,
                        off,
                        &got[at..(at + 8).min(n)],
                        &want[at..(at + 8).min(n)],
                    ));
                }
            }
            eprintln!(
                "SN_VERIFY_WEIGHTS: {} tensors compared against the file at their resolved address, {} mismatched",
                checked,
                bad.len()
            );
            for b in bad.iter().take(12) {
                eprintln!("SN_VERIFY_WEIGHTS: {b}");
            }
            if !bad.is_empty() {
                return Err(Error::msg(format!(
                    "SN_VERIFY_WEIGHTS: {} tensor names do not resolve to their own bytes",
                    bad.len()
                )));
            }
        }
        let bases = Bases {
            activations: sub.activations()?.addr(),
            weights: sub.weights()?.addr(),
            caches: sub.caches()?.addr(),
            pinned: pinned_base,
        };
        let mut seqs = Vec::new();
        for seq in 0..cfg.n_seq {
            let args = CacheArgs {
                layout: &cache_layout,
                seq,
                kind: cfg.kv,
                mtp: false,
            };
            let spec = decode::compile_with_caches(
                plan,
                &slots,
                bases,
                layout.activations.total(),
                cfg.fusion,
                &resolve,
                &args,
            )?;
            if spec.pending() != 0 {
                let mut names: Vec<&str> = spec
                    .ops
                    .iter()
                    .filter(|o| o.pending)
                    .map(|o| o.kernel.as_str())
                    .collect();
                names.sort();
                names.dedup();
                return Err(Error::msg(format!(
                    "the cached program still has {} pending launches: {:?} - Phase 6 cannot run a forward without them",
                    spec.pending(),
                    names
                )));
            }
            let stream = sub.new_stream()?;
            let mut b = ProgramBuilder::new(&sub.dev);
            // `spec.build` appends every op; the drop list is applied by rebuilding without them.
            // A `&[String]` filter is deliberately in the driver and not in the compiler: the count
            // the report shows must stay the true one.
            let drop = |o: &crate::decode::OpSpec| -> bool {
                cfg.drop_classes.iter().any(|c| c == o.class)
                    || cfg
                        .drop_match
                        .as_deref()
                        .is_some_and(|m| o.label.contains(m))
            };
            if !cfg.drop_classes.is_empty() || cfg.drop_match.is_some() {
                let spec2 = ProgramSpec {
                    ops: spec.ops.iter().filter(|o| !drop(o)).cloned().collect(),
                    inputs: spec.inputs.clone(),
                    fusion: spec.fusion,
                    arena_bytes: spec.arena_bytes,
                    exec_ends: Vec::new(),
                };
                let n = spec2.build(&reg, &mut b, false)?;
                let _ = n;
            } else {
                let n = spec.build(&reg, &mut b, true)?;
                let _ = n;
            }
            let program = b.finish();
            // Warm up once outside capture (the first launch of a module loads code), then capture.
            if std::env::var("SN_DEBUG_OPS").is_ok() {
                crate::program::stepped_launch(&sub.dev, stream, &program, &mut |_| {})?;
            }
            program.launch(&sub.dev, stream)?;
            check(
                "warmup sync",
                sub.dev.api.hipStreamSynchronize.unwrap()(stream),
                &sub.dev.api,
            )?;
            let graph = Graph::capture(&sub.dev, stream, &program)?;
            sub.destroy_stream(stream);
            seqs.push(SeqProgram {
                spec,
                program,
                graph,
            });
        }

        // Undo the warm-up's effect on the caches: every sequence starts empty.
        sub.caches()?.zero(&sub.dev.api)?;

        if std::env::var_os("SN_SNAP_DBG").is_some() {
            eprintln!(
                "SNAPDBG bases weights {:p} activations {:p} caches {:p}",
                sub.weights()
                    .map(|s| s.ptr())
                    .unwrap_or(std::ptr::null_mut()),
                sub.activations()
                    .map(|s| s.ptr())
                    .unwrap_or(std::ptr::null_mut()),
                sub.caches()
                    .map(|s| s.ptr())
                    .unwrap_or(std::ptr::null_mut())
            );
            eprintln!("SNAPDBG ACTUAL caches slab bytes = {} ; layout cache_bytes = {} ; n_snap = {} ; n_seq = {} ; state_bytes = {} conv_bytes = {} gdn_execs = {}", sub.caches().map(|c| c.len()).unwrap_or(0), cache_bytes, geom.n_snap, geom.n_seq, geom.state_bytes(), geom.conv_bytes(), cache_layout.gdn_exec.len());
            if let (Ok(s0), Ok(c0)) = (
                cache_layout.snapshot_state(geom.n_seq - 1, geom.n_snap - 1),
                cache_layout.snapshot_conv(geom.n_seq - 1, geom.n_snap - 1),
            ) {
                eprintln!(
                    "SNAPDBG last snapshot seq {} slot {} state {} conv {} end {}",
                    geom.n_seq - 1,
                    geom.n_snap - 1,
                    s0,
                    c0,
                    c0 + geom.conv_bytes() * cache_layout.gdn_exec.len()
                );
            }
        }
        // The rollback copy is one launch per region kind, which is only true if the live GDN
        // regions are uniformly strided. Assert it against the reserved offsets rather than trusting
        // the reservation order.
        let gdn_stride = {
            let s = cache_layout.gdn_live_stride()?;
            if cache_layout.gdn_exec.len() > 1 {
                // Checked for every sequence: a layout that steps correctly for sequence 0 and not
                // for the rest would roll one session back onto another's state, which is a wrong
                // answer with no symptom until the second conversation.
                for seq in 0..cfg.n_seq {
                    let a = cache_layout.state(cache_layout.gdn_exec[0], seq)?;
                    let b = cache_layout.state(cache_layout.gdn_exec[1], seq)?;
                    if b - a != s {
                        return Err(Error::msg(format!(
                            "GDN state regions are not uniformly strided for sequence {seq} ({a}, {b}, stride {s}) - the rollback and session-snapshot copies cannot address them in one launch"
                        )));
                    }
                }
            }
            s
        };
        Ok(Engine {
            sub,
            reg,
            cache_layout,
            slots,
            sessions: Sessions::new(cfg.n_seq, cfg.n_snap.max(n_draft)),
            seqs,
            pf: Vec::new(),
            vocab: plan.hp.vocab,
            n_positions,
            weights_len,
            plan: plan.clone(),
            fusion: cfg.fusion,
            kv: cfg.kv,
            bases,
            arena_bytes: act_bytes,
            wmap: names,
            n_chunk: cfg.n_chunk,
            sampled: Vec::new(),
            sampled_range: 0..0,
            n_ctx: geom.n_ctx,
            n_draft,
            mtp_exec: if n_draft > 0 {
                plan.execs.iter().position(|e| e.mtp != 0)
            } else {
                None
            },
            draft: None,
            verify: Vec::new(),
            gdn_stride,
            drop_classes: cfg.drop_classes.clone(),
            drop_match: cfg.drop_match.clone(),
        })
    }

    pub fn cache_report(&self) -> String {
        self.cache_layout.report()
    }

    pub fn sessions(&self) -> &Sessions {
        &self.sessions
    }
    pub fn sessions_mut(&mut self) -> &mut Sessions {
        &mut self.sessions
    }
    pub fn program(&self, seq: usize) -> &ProgramSpec {
        &self.seqs[seq].spec
    }
    pub fn ops_for(&self, seq: usize) -> usize {
        self.seqs[seq].program.len()
    }
    pub fn substrate(&self) -> &Substrate {
        &self.sub
    }
    pub fn registry(&self) -> &KernelRegistry {
        &self.reg
    }
    pub fn slots(&self) -> &Slots {
        &self.slots
    }

    /// Stage one step into pinned memory: the token id, the position, and the meta rows. This is
    /// the only host write a decode step makes.
    pub fn stage(&mut self, seq: usize, token: u32, pos: u32) -> Result<()> {
        self.sessions.append(seq, pos)?;
        let pinned = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned input slot"))?;
        let bytes = pinned.as_mut_bytes();
        bytes[decode::PIN_POS..decode::PIN_POS + 4].copy_from_slice(&pos.to_le_bytes());
        bytes[decode::PIN_TOKEN..decode::PIN_TOKEN + 4].copy_from_slice(&token.to_le_bytes());
        let meta = self.sessions.meta_bytes();
        bytes[decode::PIN_META..decode::PIN_META + meta.len()].copy_from_slice(&meta);
        Ok(())
    }

    /// Run one token through the captured program. No allocation, no `hipMemcpy` other than the
    /// pinned staging, one graph launch (design-plan §8 "no CPU work in the decode loop").
    pub fn step(&mut self, seq: usize, token: u32, pos: u32) -> Result<()> {
        self.stage(seq, token, pos)?;
        // The greedy graph unless a request has asked for something else; `enable_sampler` is what
        // makes the other one exist, and it is called by the request layer, not by `open`.
        if self.sampled.is_empty() {
            self.seqs[seq]
                .graph
                .replay(&self.sub.dev, self.sub.stream)?;
        } else {
            self.sampled[seq]
                .graph
                .replay(&self.sub.dev, self.sub.stream)?;
        }
        self.sub.sync()
    }

    // ---- Phase 10.4: the sampled program ------------------------------------------------------

    /// Build (once per process) the sampled variant of every sequence's program and capture it. Called
    /// by the first request that asks for anything but greedy; the greedy path never pays for it.
    ///
    /// The program is the greedy op list with its `sample`-class op replaced by the chain (see
    /// [`sample::sampled_spec`]), so "only the tail differs from the measured program" is a property of
    /// this code rather than a claim about it.
    pub fn enable_sampler(&mut self) -> Result<()> {
        if !self.sampled.is_empty() {
            return Ok(());
        }
        let mut out = Vec::new();
        let mut range = 0..0;
        for seq in 0..self.seqs.len() {
            let (spec, r) =
                sample::sampled_spec(&self.seqs[seq].spec, &self.slots, &self.bases, self.vocab)?;
            // `sampled_spec`'s range is an index into the *spec*'s op list; a built program starts with
            // its pinned input nodes, so every program index is shifted by how many there are. Reading
            // a stale pinned slot is exactly what a wrong window produces, and it looks like a wrong
            // sampler rather than a launch that never happened.
            if spec.pending() != 0 {
                return Err(Error::msg("the sampled program has pending launches"));
            }
            let mut b = ProgramBuilder::new(&self.sub.dev);
            spec.build(&self.reg, &mut b, true)?;
            let program = b.finish();
            let stream = self.sub.new_stream()?;
            // Warm up outside the capture: the sampler kernels run here for the first time, and a module
            // load inside a stream capture is a hang nobody diagnoses.
            program.launch(&self.sub.dev, stream)?;
            check(
                "sampled warmup",
                self.sub.dev.api.hipStreamSynchronize.unwrap()(stream),
                &self.sub.dev.api,
            )?;
            let graph = Graph::capture(&self.sub.dev, stream, &program)?;
            self.sub.destroy_stream(stream);
            let shift = spec.inputs.len();
            range = (r.start + shift)..(r.end + shift);
            assert_eq!(
                program.len(),
                spec.ops.len() + shift,
                "the sampled program is not the spec plus its input nodes"
            );
            out.push(SeqProgram {
                spec,
                program,
                graph,
            });
        }
        self.sampled = out;
        self.sampled_range = range;
        Ok(())
    }

    /// True once the sampled program exists, i.e. for the duration of any request that samples.
    pub fn sampler_enabled(&self) -> bool {
        !self.sampled.is_empty()
    }

    /// The greedy decode program's spec: the op list every earlier phase's count and every
    /// `Docs/bench.md` number was taken from.
    pub fn decode_spec(&self) -> &ProgramSpec {
        &self.seqs[0].spec
    }

    /// The sampled program's op count, 0 before [`Engine::enable_sampler`].
    pub fn sampled_ops(&self) -> usize {
        self.sampled.first().map(|s| s.spec.len()).unwrap_or(0)
    }

    /// The sampler chain's op range inside the sampled program. `sn gpu sample` launches exactly this
    /// range, which is what makes the gate measure the launches a served request replays rather than a
    /// second copy of the kernels.
    pub fn sampler_range(&self) -> std::ops::Range<usize> {
        self.sampled_range.clone()
    }

    /// Launch ops `from..to` of the sampled program without the graph. Gate and bisect path.
    pub fn launch_sampled_ops(&mut self, seq: usize, from: usize, to: usize) -> Result<()> {
        if self.sampled.is_empty() {
            return Err(Error::msg(
                "the sampled program is not built (enable_sampler)",
            ));
        }
        self.sampled[seq]
            .program
            .launch_range(&self.sub.dev, self.sub.stream, from, to)?;
        self.sub.sync()
    }

    /// Stage one step's sampling parameters and the penalty window (the accepted tokens, newest last).
    /// `step` is the index of the token about to be sampled *within this request*, which is what makes
    /// the random stream a function of the request rather than of the process.
    pub fn stage_sampler(
        &mut self,
        p: &sn_core::sampler::Params,
        history: &[u32],
        step: u32,
        mask_on: bool,
    ) -> Result<()> {
        let vocab = self.vocab;
        let staged = {
            let pinned = self
                .sub
                .io_mut()
                .ok_or_else(|| Error::msg("no pinned slot"))?;
            let bytes = pinned.as_mut_bytes();
            let ring_n = sample::stage_params(bytes, p, vocab, step, mask_on, history.len());
            let start = history.len().saturating_sub(ring_n);
            sample::stage_ring(bytes, &history[start..], ring_n);
            ring_n
        };
        if staged == 0
            && p.penalty_last_n > 0
            && (p.repeat != 1.0 || p.freq != 0.0 || p.present != 0.0)
        {
            // The window is on but nothing was staged: the penalties would be silently inert, which is
            // a wrong answer that looks like a stylistic preference.
            return Err(Error::msg(
                "penalties are enabled but no token history was staged",
            ));
        }
        Ok(())
    }

    /// Upload a grammar mask (one bit per token) into the device slot the chain reads. This is the one
    /// per-token `hipMemcpy` the engine makes, and only a request that asked for a grammar pays it —
    /// the design plan scopes constrained decoding as the documented exception to P1 for this reason.
    pub fn stage_mask(&mut self, mask: &[u8]) -> Result<()> {
        let want = self.vocab.div_ceil(8);
        if mask.len() != want {
            return Err(Error::msg(format!(
                "a grammar mask for {} tokens is {} bytes, got {}",
                self.vocab,
                want,
                mask.len()
            )));
        }
        let dst = self.bases.activations + self.slots.s_mask as u64;
        sample::upload_mask(&self.sub.dev.api, dst, mask, self.sub.stream)
    }

    /// The chosen token's log-probability and the staged `top_logprobs` pairs the last replay left in
    /// pinned memory — written by the sample op, so they cost no logits read-back.
    pub fn sampled_logprob(&mut self) -> Result<(f32, Vec<(u32, f32)>)> {
        let io = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned slot"))?;
        Ok(sample::read_logp(io.as_mut_bytes()))
    }

    /// Issue by hand the two pinned copies the sampled graph makes as input nodes: the parameter block
    /// and the penalty window. A gate that launches the chain's op range *without* the graph needs
    /// these, because the input nodes live at the head of the program, not next to the chain — and doing
    /// it explicitly is also the clearest statement of what a sampled step stages.
    pub fn sync_sampler_inputs(&mut self) -> Result<()> {
        let (pin_dev, ring_dev) = (
            self.bases.activations + self.slots.s_pin as u64,
            self.bases.activations + self.slots.s_ring as u64,
        );
        let io = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned slot"))?;
        let addr = io.addr();
        let api = self.sub.dev.api;
        for (dst, src, len) in [
            (
                pin_dev,
                addr + sample::PIN_SAMP as u64,
                4 * sample::PARAMS_WORDS,
            ),
            (
                ring_dev,
                addr + sample::PIN_RING as u64,
                4 * sample::MAX_RING,
            ),
        ] {
            check(
                "hipMemcpyAsync(sampler inputs)",
                api.hipMemcpyAsync.unwrap()(
                    dst as *mut std::ffi::c_void,
                    src as *const std::ffi::c_void,
                    len,
                    crate::hip::MEMCPY_HOST_TO_DEVICE,
                    self.sub.stream,
                ),
                &api,
            )?;
        }
        Ok(())
    }

    /// Overwrite the head with logits. Only a gate or a bisect wants this: it is how `sn gpu sample`
    /// feeds the chain a distribution of its choosing without running a forward at all.
    pub fn write_logits(&mut self, logits: &[f32]) -> Result<()> {
        if logits.len() != self.vocab {
            return Err(Error::msg(format!(
                "wrote {} logits into a {vocab}-wide head",
                logits.len(),
                vocab = self.vocab
            )));
        }
        let dst = self.bases.activations + self.slots.head as u64;
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        check(
            "hipMemcpy(logits)",
            self.sub.dev.api.hipMemcpy.unwrap()(
                dst as *mut std::ffi::c_void,
                bytes.as_ptr() as *const std::ffi::c_void,
                bytes.len(),
                crate::hip::MEMCPY_HOST_TO_DEVICE,
            ),
            &self.sub.dev.api,
        )
    }

    /// The compiled prefill program for one chunk length, if this engine has built one. Its op list
    /// is the Phase 8 answer to "what does a chunk cost": the same `ProgramSpec` report as decode,
    /// with the token dimension folded into each launch.
    pub fn prefill_spec(&self, seq: usize, t: usize) -> Option<&ProgramSpec> {
        self.pf
            .iter()
            .find(|p| p.seq == seq && p.t == t)
            .map(|p| &p.spec)
    }

    /// Run ops `from..to` of the prefill program for a chunk, without the graph, and stop. Used by
    /// the prefill stage bisect: "the chunked forward is wrong, which execution is wrong" needs the
    /// same pause-anywhere property the decode stage bisect has.
    pub fn prefill_launch_ops(
        &mut self,
        seq: usize,
        t: usize,
        from: usize,
        to: usize,
    ) -> Result<()> {
        self.build_prefill(seq, t)?;
        let i = self
            .pf
            .iter()
            .position(|p| p.seq == seq && p.t == t)
            .unwrap();
        self.pf[i]
            .program
            .launch_range(&self.sub.dev, self.sub.stream, from, to)?;
        self.sub.sync()
    }

    /// The chunk program's ops as text, for `sn gpu pfstages --dump`: bisecting a wrong chunk means
    /// reading the arguments the chunk program actually emits against the ones the decode program
    /// emits, and the two are only comparable on screen.
    /// Phase 9: the same three views of the **verify** program that `prefill_*` gives of the chunk
    /// program, for `sn gpu pfstages --verify`. The two programs share the trunk walk, so the
    /// boundaries line up by execution id, and the only differences between them are the three
    /// Phase 9 options - which is exactly what makes the comparison useful: a boundary where the
    /// verify program leaves the per-token reference names one of those options.
    fn verify_idx(&mut self, seq: usize, t: usize) -> Result<usize> {
        self.spec_programs(seq)?;
        match self.verify.iter().position(|p| p.seq == seq && p.t == t) {
            Some(i) => Ok(i),
            None => Err(Error::msg(format!(
                "no verify program for seq {seq} at t = {t}; this engine was opened with n_draft = {}, so verify runs t = {}",
                self.n_draft,
                self.n_draft + 1
            ))),
        }
    }

    pub fn verify_exec_ends(&mut self, seq: usize, t: usize) -> Result<Vec<(usize, usize)>> {
        let i = self.verify_idx(seq, t)?;
        Ok(self.verify[i].spec.exec_ends.clone())
    }

    pub fn verify_launch_ops(
        &mut self,
        seq: usize,
        t: usize,
        from: usize,
        to: usize,
    ) -> Result<()> {
        let i = self.verify_idx(seq, t)?;
        self.verify[i]
            .program
            .launch_range(&self.sub.dev, self.sub.stream, from, to)?;
        self.sub.sync()
    }

    pub fn verify_ops(
        &mut self,
        seq: usize,
        t: usize,
        from: usize,
        to: usize,
    ) -> Result<Vec<String>> {
        let i = self.verify_idx(seq, t)?;
        let p = &self.verify[i].program;
        let to = to.min(p.ops().len());
        Ok(p.ops()[from..to].iter().map(|o| o.describe()).collect())
    }

    pub fn prefill_ops(
        &mut self,
        seq: usize,
        t: usize,
        from: usize,
        to: usize,
    ) -> Result<Vec<String>> {
        self.build_prefill(seq, t)?;
        let i = self
            .pf
            .iter()
            .position(|p| p.seq == seq && p.t == t)
            .unwrap();
        let p = &self.pf[i].program;
        let to = to.min(p.ops().len());
        Ok(p.ops()[from..to].iter().map(|o| o.describe()).collect())
    }

    /// The decode program's ops as text, for the same comparison as `prefill_ops`.
    pub fn decode_ops(&self, seq: usize, to: usize) -> Vec<String> {
        let p = &self.seqs[seq].program;
        let to = to.min(p.ops().len());
        p.ops()[..to].iter().map(|o| o.describe()).collect()
    }

    /// `(execution, exclusive op end)` for a chunk program, building it if needed.
    pub fn prefill_exec_ends(&mut self, seq: usize, t: usize) -> Result<Vec<(usize, usize)>> {
        self.build_prefill(seq, t)?;
        let i = self
            .pf
            .iter()
            .position(|p| p.seq == seq && p.t == t)
            .unwrap();
        Ok(self.pf[i].spec.exec_ends.clone())
    }

    /// Prefill a chunk of exactly `t` tokens: stage it, run it, and — the first time this size is
    /// seen — capture its graph for the next one.
    fn prefill_chunk(&mut self, seq: usize, ids: &[u32], positions: &[u32]) -> Result<()> {
        let t = ids.len();
        self.stage_chunk(seq, ids, positions)?;
        let idx = match self.pf.iter().position(|p| p.t == t && p.seq == seq) {
            Some(i) => i,
            None => {
                self.build_prefill(seq, t)?;
                self.pf.len() - 1
            }
        };
        if let Some(g) = &self.pf[idx].graph {
            g.replay(&self.sub.dev, self.sub.stream)?;
        } else {
            self.pf[idx]
                .program
                .launch(&self.sub.dev, self.sub.stream)?;
            // Warm now, useful from the next chunk of this size on.
            self.sub.sync()?;
            let stream = self.sub.new_stream()?;
            let g = Graph::capture(&self.sub.dev, stream, &self.pf[idx].program);
            self.sub.destroy_stream(stream);
            self.pf[idx].graph = Some(g?);
        }
        self.sub.sync()
    }

    /// Compile the program for a chunk of `t` tokens and build it. Graphs are per **exact** chunk
    /// length, so every grid is sized for the tokens it runs and no launch computes a padding token
    /// or reads a cache row that was never written.
    fn build_prefill(&mut self, seq: usize, t: usize) -> Result<()> {
        if t == 0 || t > self.n_chunk {
            return Err(Error::msg(format!(
                "a chunk of {t} tokens needs an engine built with n_chunk >= {t} (this one has {})",
                self.n_chunk
            )));
        }
        let bases = self.bases;
        let arena = self.arena_bytes;
        let fusion = self.fusion;
        let resolve = |name: &str| -> Result<(u64, String)> {
            self.wmap
                .get(name)
                .cloned()
                .ok_or_else(|| Error::msg(format!("{name}: not in the loaded model")))
        };
        let spec = {
            let args = CacheArgs {
                layout: &self.cache_layout,
                seq,
                kind: self.kv,
                mtp: false,
            };
            prefill::compile_chunk(
                &self.plan,
                &self.slots,
                bases,
                arena,
                fusion,
                &resolve,
                &args,
                t,
            )?
        };
        if spec.pending() != 0 {
            let mut names: Vec<&str> = spec
                .ops
                .iter()
                .filter(|o| o.pending)
                .map(|o| o.kernel.as_str())
                .collect();
            names.sort();
            names.dedup();
            return Err(Error::msg(format!(
                "the prefill program still has {} pending launches: {:?}",
                spec.pending(),
                names
            )));
        }
        let mut b = ProgramBuilder::new(&self.sub.dev);
        spec.build(&self.reg, &mut b, true)?;
        let program = b.finish();
        self.pf.push(PrefillProgram {
            t,
            seq,
            spec,
            program,
            graph: None,
        });
        Ok(())
    }

    /// Stage one chunk into pinned memory: its token ids, its positions, and the meta rows. The
    /// sequence's length advances by the whole chunk before anything launches, because the graph
    /// derives *every* row index of the chunk from the device-side length (`len - T + t`).
    pub fn stage_chunk(&mut self, seq: usize, ids: &[u32], positions: &[u32]) -> Result<()> {
        let t = ids.len();
        if t != positions.len() {
            return Err(Error::msg(format!(
                "stage_chunk: {t} ids but {} positions",
                positions.len()
            )));
        }
        if t == 0 {
            return Err(Error::msg("stage_chunk: an empty chunk"));
        }
        if self.sessions.len(seq) + t > self.n_ctx {
            return Err(Error::msg(format!(
                "a chunk of {t} tokens does not fit: sequence {seq} holds {} of {} positions",
                self.sessions.len(seq),
                self.n_ctx
            )));
        }
        for &p in positions {
            if p as usize >= self.n_positions {
                return Err(Error::msg(format!(
                    "position {p} is past the {} positions this engine was built for",
                    self.n_positions
                )));
            }
            self.sessions.append(seq, p)?;
        }
        let meta = self.sessions.meta_bytes();
        let pinned = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned input slot"))?;
        let bytes = pinned.as_mut_bytes();
        let need = prefill::pinned_bytes(t, self.sessions.n_seq());
        if bytes.len() < need {
            return Err(Error::msg(format!(
                "the pinned slot holds {} bytes; a chunk of {t} tokens needs {need}",
                bytes.len()
            )));
        }
        for (k, id) in ids.iter().enumerate() {
            bytes[prefill::PIN_PF_IDS + 4 * k..prefill::PIN_PF_IDS + 4 * k + 4]
                .copy_from_slice(&id.to_le_bytes());
        }
        let po = prefill::PIN_PF_IDS + 4 * t;
        for (k, p) in positions.iter().enumerate() {
            bytes[po + 4 * k..po + 4 * k + 4].copy_from_slice(&p.to_le_bytes());
        }
        bytes[decode::PIN_META..decode::PIN_META + meta.len()].copy_from_slice(&meta);
        Ok(())
    }

    /// Prefill a prompt in chunks (design-plan §7 Phase 8), leaving the sequence exactly where the
    /// decode loop expects to continue: KV rows appended, GDN state current, length advanced, and
    /// the argmax of the last chunk's final token in the pinned slot.
    ///
    /// The host stages chunk `k+1`'s ids and positions while the device is still busy with chunk `k`
    /// — the staging is a write into memory the device already maps, so there is nothing to overlap
    /// *with* a copy: the only H2D transfer in a chunked prefill is the graph's own input nodes.
    pub fn prefill(&mut self, seq: usize, prompt: &[u32], chunk: usize) -> Result<()> {
        if prompt.is_empty() {
            return Err(Error::msg("prefill needs at least one prompt token"));
        }
        let chunk = chunk.clamp(1, self.n_chunk.max(1));
        let mut at = 0usize;
        for &t in &chunk_lengths(prompt.len(), chunk) {
            let start = self.sessions.last_pos(seq) + 1;
            let ids = &prompt[at..at + t];
            let positions: Vec<u32> = (0..t).map(|k| (start + k as i64) as u32).collect();
            self.prefill_chunk(seq, ids, &positions)?;
            at += t;
        }
        Ok(())
    }

    /// Time `steps` graph replays with device events. Nothing else is in the loop: no staging, no
    /// read-back, no sampling. This is the number the Phase 7 gate is written in (t/s at a given
    /// `n_ctx`), and the difference between two of them (`--drop <class>`) is the per-class cost.
    pub fn bench_replay(&mut self, seq: usize, steps: usize) -> Result<f64> {
        let t = crate::program::Timer::new(&self.sub.dev)?;
        // One warm-up replay so the modules and the graph are resident, then the measured run.
        self.seqs[seq]
            .graph
            .replay(&self.sub.dev, self.sub.stream)?;
        self.sub.sync()?;
        t.begin(&self.sub.dev, self.sub.stream)?;
        for _ in 0..steps {
            self.seqs[seq]
                .graph
                .replay(&self.sub.dev, self.sub.stream)?;
        }
        let ms = t.end_ms(&self.sub.dev, self.sub.stream)?;
        self.sub.sync()?;
        Ok(ms)
    }

    /// The logits the last step left in the arena.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let n = self.vocab;
        self.read_f32(self.slots.head, n)
    }

    /// Read `n` f32 activations back from the arena. Debug/bisect only — nothing in a decode loop
    /// calls this.
    pub fn read_f32(&self, off: usize, n: usize) -> Result<Vec<f32>> {
        let raw = self.sub.activations()?.read(&self.dev_api(), off, n * 4)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Read `n` f32 back from one sequence's GDN state region (`off` is a `CacheLayout::state`
    /// offset). Debug/bisect only.
    pub fn read_cache_f32(&self, off: u64, n: usize) -> Result<Vec<f32>> {
        let raw = self
            .sub
            .caches()?
            .read(&self.dev_api(), off as usize, n * 4)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// The GDN state / conv region offsets of one execution for one sequence.
    pub fn gdn_regions(&self, exec: usize, seq: usize) -> Result<(u64, u64)> {
        Ok((
            self.cache_layout.state(exec, seq)? as u64,
            self.cache_layout.conv(exec, seq)? as u64,
        ))
    }

    /// Stage inputs once, then launch ops `from..to` of the sequence's program **without** the
    /// graph. Used by the stage bisect (`sn gpu stages`): calling it repeatedly with successive
    /// ranges runs one pass over the program and stops anywhere, which is what makes "the first
    /// execution whose output disagrees with the reference" a question with an answer. Also the tool
    /// for timing a section of the program with events. Staging is separate because staging appends
    /// to the sequence's cache length: once per token, not once per range.
    pub fn launch_ops(&mut self, seq: usize, from: usize, to: usize) -> Result<()> {
        self.seqs[seq]
            .program
            .launch_range(&self.sub.dev, self.sub.stream, from, to)?;
        self.sub.sync()
    }

    /// The whole program, without the graph.
    pub fn launch_all(&mut self, seq: usize) -> Result<()> {
        let to = self.seqs[seq].program.len();
        self.launch_ops(seq, 0, to)
    }

    fn dev_api(&self) -> crate::hip::HipApi {
        self.sub.dev.api
    }

    /// The token id the last replay's argmax wrote into the pinned slot. Four bytes, read from
    /// memory the device already maps - no copy, no CPU pass over the vocabulary.
    pub fn sampled(&mut self) -> Result<u32> {
        let io = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned slot to sample from"))?;
        let b = io.as_mut_bytes();
        Ok(u32::from_le_bytes([
            b[decode::PIN_SAMPLE],
            b[decode::PIN_SAMPLE + 1],
            b[decode::PIN_SAMPLE + 2],
            b[decode::PIN_SAMPLE + 3],
        ]))
    }

    /// Prefill, then decode `n_new` tokens greedily. Returns the sampled tokens (excluding the
    /// prompt). `stop_at` samples nothing for prompt tokens but still runs them.
    ///
    /// `chunk == 0` keeps the Phase 6/7 prefill loop (one token per replay), which is the path the
    /// Phase 8 gate compares against; any other value runs the chunked fast path.
    /// The plain greedy decode: prefill, then one token per graph replay.
    ///
    /// `row_logits` is the opt-in 1 MB read-back described at [`Engine::generate_with`].
    pub fn generate(
        &mut self,
        seq: usize,
        prompt: &[u32],
        n_new: usize,
        chunk: usize,
        on_token: impl FnMut(usize, u32, &[f32]),
    ) -> Result<Vec<u32>> {
        self.generate_with(seq, prompt, n_new, chunk, false, on_token)
    }

    pub fn generate_with(
        &mut self,
        seq: usize,
        prompt: &[u32],
        n_new: usize,
        chunk: usize,
        row_logits: bool,
        on_token: impl FnMut(usize, u32, &[f32]),
    ) -> Result<Vec<u32>> {
        Ok(self
            .generate_inner(seq, prompt, n_new, chunk, row_logits, &[], on_token)?
            .0)
    }

    /// The raw-id form of the request-level stopping rules (design-plan §10.4 item 1): the same decode
    /// loop, but it also ends on an end-of-turn id.
    ///
    /// Only the id-level rule lives here. Stop *sequences* are a property of the decoded text, and a
    /// loop that has ids but no vocabulary cannot apply them — that half belongs to
    /// [`crate::generate::drive`], which is where the text-level request loop runs. Keeping the two
    /// apart is deliberate: the golden checks and the Phase 9 comparisons go through this function and
    /// must keep stepping a fixed number of times, so `eos` is empty for them.
    // Eight positional arguments because a decode call is positional: slot, prompt, budget, chunk, read-back, stop ids, callback.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stopped(
        &mut self,
        seq: usize,
        prompt: &[u32],
        n_new: usize,
        chunk: usize,
        row_logits: bool,
        eos: &[u32],
        on_token: impl FnMut(usize, u32, &[f32]),
    ) -> Result<(Vec<u32>, crate::generate::Reason)> {
        self.generate_inner(seq, prompt, n_new, chunk, row_logits, eos, on_token)
    }

    #[allow(clippy::too_many_arguments)] // as `generate_stopped`
    fn generate_inner(
        &mut self,
        seq: usize,
        prompt: &[u32],
        n_new: usize,
        chunk: usize,
        row_logits: bool,
        eos: &[u32],
        mut on_token: impl FnMut(usize, u32, &[f32]),
    ) -> Result<(Vec<u32>, crate::generate::Reason)> {
        if prompt.is_empty() {
            return Err(Error::msg("generate needs at least one prompt token"));
        }
        let mut out = Vec::new();
        let mut pos = 0u32;
        // Below 8 prompt tokens a chunk program costs more than it saves: building and capturing it
        // is ~0.4 s per distinct chunk length, which is longer than the whole per-token forward for
        // a prompt that short (`sn run -m .. -n 4`: 9.4 t/s chunked vs 19.2 t/s not). At 16 tokens
        // the crossover is already behind us (26 vs 19 t/s measured, `Docs/bench.md` §7.2), so this
        // guard only exists for the "prompt is one sentence" case. `chunk = 1` is still allowed on
        // purpose: it runs the chunk program one token at a time, which is how the prefill path is
        // bisected against the decode path (`sn gpu pfstages`, `--pp-check --chunk 1`).
        let chunk = if chunk >= 2 && prompt.len() >= 8 {
            chunk
        } else {
            0
        };
        if chunk >= 1 {
            self.prefill(seq, prompt, chunk)?;
            pos = self.sessions.len(seq) as u32;
            let next = self.sampled()?;
            out.push(next);
            on_token(prompt.len(), next, &[]);
            if eos.contains(&next) {
                return Ok((out, crate::generate::Reason::Eos));
            }
        } else {
            for (t, &tok) in prompt.iter().enumerate() {
                self.step(seq, tok, pos)?;
                pos += 1;
                if t + 1 == prompt.len() {
                    let next = self.sampled()?;
                    out.push(next);
                    on_token(prompt.len(), next, &[]);
                    if eos.contains(&next) {
                        return Ok((out, crate::generate::Reason::Eos));
                    }
                }
            }
        }
        let mut cur = *out
            .last()
            .ok_or_else(|| Error::msg("no token sampled after the prompt"))?;
        let mut stopped = crate::generate::Reason::MaxTokens;
        for _ in 0..n_new {
            if pos as usize >= self.n_positions {
                return Err(Error::msg(format!(
                    "position {pos} is past the {} positions this engine was built for",
                    self.n_positions
                )));
            }
            self.step(seq, cur, pos)?;
            pos += 1;
            cur = self.sampled()?;
            out.push(cur);
            // `--sp-check` reads the distribution each emitted token came from; the measurement path
            // passes `row_logits = false` and pays no host traffic (it is a 1 MB read-back).
            let lg = if row_logits {
                self.logits()?
            } else {
                Vec::new()
            };
            on_token(pos as usize, cur, &lg);
            if eos.contains(&cur) {
                // Reported, and the token is kept: it is part of the transcript the next turn reuses.
                stopped = crate::generate::Reason::Eos;
                break;
            }
        }
        Ok((out, stopped))
    }

    /// Clear one sequence's caches: KV by resetting its length (append-only storage needs no
    /// zeroing - a row is unread until it is written), GDN state by zeroing **that sequence's**
    /// regions with `Slab::clear_range`.
    ///
    /// The GDN state cannot be treated like the KV cache: the recurrence reads the state before it
    /// writes it, so a row that was never written still contributes whatever is in memory. Zeroing
    /// is required, and it has to be per-sequence - the blunt whole-slab `hipMemset` this replaced
    /// (a) cost 88 MB per call per sequence and (b) wiped every other sequence's state while only
    /// resetting one session, which is a wrong-answer bug the moment `n_seq > 1`.
    pub fn reset(&mut self, seq: usize) -> Result<()> {
        let n = self
            .cache_layout
            .geom
            .as_ref()
            .map(|g| g.n_seq)
            .unwrap_or(1);
        if seq >= n {
            return Err(Error::msg(format!("reset: sequence {seq} of {n}")));
        }
        {
            let (cache, g) = (self.sub.caches()?, self.cache_layout.geom.as_ref().unwrap());
            let (sb, cb) = (g.state_bytes(), g.conv_bytes());
            for &ex in &self.cache_layout.gdn_exec {
                let st = self.cache_layout.state(ex, seq)?;
                let cv = self.cache_layout.conv(ex, seq)?;
                cache.clear_range(&self.dev_api(), st, sb)?;
                cache.clear_range(&self.dev_api(), cv, cb)?;
            }
        }
        self.sessions.reset(seq)?;
        // Publish the new length immediately: the pinned meta rows are what the program reads, and a
        // caller who resets and then launches without staging must not run against the old length.
        let meta = self.sessions.meta_bytes();
        let p = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned slot"))?;
        let b = p.as_mut_bytes();
        b[decode::PIN_META..decode::PIN_META + meta.len()].copy_from_slice(&meta);
        Ok(())
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > bv {
            bv = *x;
            best = i;
        }
    }
    best
}

/// The token ids of a golden prompt (`Docs/golden/tokens/*.ids`), produced by the reference
/// tokenizer (`Tools/tok`); the GGUF BPE tokenizer is Phase 10 work.
pub fn read_ids(path: &str) -> Result<Vec<u32>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::msg(format!("{path}: {e}")))?;
    // The `.ids` files `Tools/tok` writes are one comma-separated line, so splitting on whitespace
    // alone returns one unparseable token (and an empty prompt, which is an error rather than a
    // wrong answer - but only if the caller checks).
    Ok(text
        .split([',', ' ', '\n', '\r', '\t'])
        .filter_map(|t| t.trim().parse::<u32>().ok())
        .collect())
}

pub fn argmax_of(v: &[f32]) -> usize {
    argmax(v)
}

/// Kept so the layout the driver reserved is inspectable from the CLI.
pub fn layout_report(l: &Layout) -> String {
    format!(
        "activations: {}\ncaches: {}\nrope positions reserved: {}\n",
        human(l.activations.total()),
        human(l.caches.total()),
        l.activations
            .slots()
            .iter()
            .find(|s| s.name == "rope_cos")
            .map(|s| s.len / 4)
            .unwrap_or(0)
    )
}

impl Engine {
    /// Cached positions this engine can address.
    pub fn n_positions(&self) -> usize {
        self.n_positions
    }
}

// ==============================================================================================
// Phase 9 · speculative decoding: draft with the MTP block, verify the whole chain in one pass.
//
// The arithmetic that makes this worth building (`Docs/design-plan.md` §5, `Docs/bench.md` §8): a
// decode step reads 8.8 GB of weights for **one** token. Verifying `K+1` candidate tokens through
// the trunk reads them **once** (`sn_gemv_*_rows` — one weight pass, `K+1` activation rows), so the
// marginal cost of a candidate is arithmetic, not bandwidth. With a draft that costs ~1 GB and a
// verify that costs ~8.8 GB, the step pays iff a meaningful fraction of drafts are accepted — which
// is why the acceptance rate is a reported number here and not a footnote.
//
// What has to be true for it to be *correct*, and where each half lives:
//
// * **KV length rollback** — host-side (`cache::Sessions`): the rows past the accepted prefix are
//   unread, and positions stay monotone.
// * **GDN state rollback** — device-side, and *inside* the verify program: a chunk of `K+1` tokens
//   publishes its state at every one of the first `K` boundaries, because the accept test can stop
//   at any of them and no host-side copy can see a boundary in the middle of a kernel. Rollback is
//   then two `sn_gdn_copy_f32` launches from the slot that matches the accepted prefix.
// * **The distribution must not move.** In `Accept::Greedy` that is structural: a draft is kept only
//   when the model's own argmax at that position *is* the draft, computed by the model's own
//   forward. `gemm::rows_checks` asserts the matmul that computed it is bit-identical to the
//   single-token GEMV, and `tests/phase9.rs` asserts the emitted token ids are identical to the
//   non-speculative run.
// ==============================================================================================

/// How a draft is accepted (design-plan §7 Phase 9: "greedy + typical-sampling acceptance").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Accept {
    /// Keep a draft only if it is exactly the model's own argmax at that position. This is the mode
    /// the Phase 9 gate ("output bit-identical to non-speculative decoding") is written in, and it
    /// cannot change the distribution: nothing is ever emitted that the plain greedy path would not
    /// have emitted at the same position.
    Greedy,
    /// Typical acceptance (Levi et al.): keep a draft while its model log-probability lies within
    /// `tau` standard deviations of the distribution's own entropy-ish centre,
    /// `|log p(x) - E[log p]| <= tau * Std[log p]`, and fall back to the model's own sample when it
    /// does not. Costs a logits read-back per verified row (1 MB each), which is why it is opt-in
    /// and why the greedy number is the one the gate quotes.
    Typical { tau: f32 },
}

/// What a speculative run did. Reported by `sn run --draft K` and asserted on by `tests/phase9.rs`:
/// an acceptance rate near 0 means the MTP program is wired wrong (wrong norm order, wrong concat
/// order, wrong position), and it is the only signal that catches those without an MTP oracle.
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub rolled_back: usize,
    /// Longest accepted chain in one cycle, and how often each length happened (`i` = i accepted).
    pub hist: Vec<usize>,
}

impl SpecStats {
    pub fn accept_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
    /// Tokens emitted per verify step — the number that decides whether speculation paid.
    pub fn per_cycle(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            (self.accepted + self.cycles) as f64 / self.cycles as f64
        }
    }
}

// (No host-side sampler lives here: with `Accept::Greedy`, and with the typical rule falling back
// to the model's own argmax, every token is chosen inside the program. The `seed` argument of
// `generate_spec` is reserved for the sampling accept rules that need one - exact rejection sampling
// against the draft's own distribution, which is Phase 10's sampler set - and is unused until then.
// A deterministic sampler that nothing calls is a second sampling implementation waiting to drift.

impl Engine {
    pub fn n_draft(&self) -> usize {
        self.n_draft
    }

    /// Build (and capture after the first direct run) the two Phase 9 programs for one sequence: the
    /// draft program (one MTP block) and the verify program (`n_draft + 1` tokens). Both are the
    /// same walks the prefill and decode paths compile, with the Phase 9 options turned on.
    pub fn spec_programs(&mut self, seq: usize) -> Result<()> {
        if self.n_draft == 0 {
            return Err(Error::msg(
                "this engine was opened with n_draft = 0 - no speculative programs",
            ));
        }
        let il = self
            .mtp_exec
            .ok_or_else(|| Error::msg("the plan has no MTP block to draft with"))?;
        let t = self.n_draft + 1;
        if !self.verify.iter().any(|p| p.seq == seq && p.t == t) {
            let spec = {
                let args = CacheArgs {
                    layout: &self.cache_layout,
                    seq,
                    kind: self.kv,
                    mtp: false,
                };
                let resolve = |name: &str| -> Result<(u64, String)> {
                    self.wmap
                        .get(name)
                        .cloned()
                        .ok_or_else(|| Error::msg(format!("{name}: not in the loaded model")))
                };
                prefill::compile_chunk_opts(
                    &self.plan,
                    &self.slots,
                    self.bases,
                    self.arena_bytes,
                    self.fusion,
                    &resolve,
                    &args,
                    prefill::ChunkOpts::verify(t),
                )?
            };
            if spec.pending() != 0 {
                let mut names: Vec<&str> = spec
                    .ops
                    .iter()
                    .filter(|o| o.pending)
                    .map(|o| o.kernel.as_str())
                    .collect();
                names.sort();
                names.dedup();
                return Err(Error::msg(format!(
                    "the verify program still has {} pending launches: {:?}",
                    spec.pending(),
                    names
                )));
            }
            let mut b = ProgramBuilder::new(&self.sub.dev);
            if self.drop_classes.is_empty() && self.drop_match.is_none() {
                spec.build(&self.reg, &mut b, true)?;
            } else {
                // The same rebuild-without-the-dropped-ops the decode program gets at `open`, so a
                // verify step's per-class cost is measurable without a profiler.
                let drop = |o: &crate::decode::OpSpec| -> bool {
                    self.drop_classes.iter().any(|c| c == o.class)
                        || self.drop_match.as_deref().is_some_and(|m| o.label.contains(m))
                };
                let spec2 = ProgramSpec {
                    ops: spec.ops.iter().filter(|o| !drop(o)).cloned().collect(),
                    inputs: spec.inputs.clone(),
                    fusion: spec.fusion,
                    arena_bytes: spec.arena_bytes,
                    exec_ends: Vec::new(),
                };
                spec2.build(&self.reg, &mut b, true)?;
            }
            self.verify.push(PrefillProgram {
                t,
                seq,
                spec,
                program: b.finish(),
                graph: None,
            });
        }
        if self.draft.is_none() {
            let spec = {
                let args = CacheArgs {
                    layout: &self.cache_layout,
                    seq,
                    kind: self.kv,
                    mtp: true,
                };
                let resolve = |name: &str| -> Result<(u64, String)> {
                    self.wmap
                        .get(name)
                        .cloned()
                        .ok_or_else(|| Error::msg(format!("{name}: not in the loaded model")))
                };
                mtp::compile_mtp(
                    &self.plan,
                    &self.slots,
                    self.bases,
                    self.arena_bytes,
                    &resolve,
                    &args,
                    il,
                )?
            };
            if spec.pending() != 0 {
                let mut names: Vec<&str> = spec
                    .ops
                    .iter()
                    .filter(|o| o.pending)
                    .map(|o| o.kernel.as_str())
                    .collect();
                names.sort();
                names.dedup();
                return Err(Error::msg(format!(
                    "the draft program still has {} pending launches: {:?}",
                    spec.pending(),
                    names
                )));
            }
            let mut b = ProgramBuilder::new(&self.sub.dev);
            spec.build(&self.reg, &mut b, true)?;
            self.draft = Some(PrefillProgram {
                t: 1,
                seq,
                spec,
                program: b.finish(),
                graph: None,
            });
        }
        Ok(())
    }

    /// Replay one of the two Phase 9 programs, capturing its graph the second time it is used (the
    /// same rule prefill chunks follow: the first run of a program is also the first time the device
    /// loads its code, and a module load inside a capture is not something to discover late).
    fn replay_spec(&mut self, draft: bool, idx: usize) -> Result<()> {
        if draft && std::env::var_os("SN_SPEC_NANSCAN").is_some() {
            return self.scan_draft_nan();
        }
        let (program, graph) = if draft {
            let p = self
                .draft
                .as_mut()
                .ok_or_else(|| Error::msg("no draft program"))?;
            (&mut p.program, &mut p.graph)
        } else {
            let p = self
                .verify
                .get_mut(idx)
                .ok_or_else(|| Error::msg("no verify program"))?;
            (&mut p.program, &mut p.graph)
        };
        if graph.is_none() {
            if std::env::var_os("SN_DEBUG_OPS").is_some() {
                // `SN_OPS_READ` adds a read-back of the staged ids/positions after every op: a
                // program that reads a position nobody staged faults inside rope, a thousand ops away
                // from the op that overwrote the row, and nothing in the trace says so.
                let api = self.sub.dev.api;
                let n = self.n_draft + 1;
                let ids = self.bases.activations + self.slots.ids as u64;
                let pos = self.bases.activations + self.slots.pos_rows as u64;
                let rd = std::env::var_os("SN_OPS_READ").is_some();
                let mut last: (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new());
                crate::program::stepped_launch(
                    &self.sub.dev,
                    self.sub.stream,
                    program,
                    &mut move |i| {
                        if rd {
                            let (a, b) = (
                                crate::program::dump_u32(&api, ids, n),
                                crate::program::dump_u32(&api, pos, n),
                            );
                            if (a.as_slice(), b.as_slice())
                                != (last.0.as_slice(), last.1.as_slice())
                            {
                                eprintln!("  after op {i}: ids {a:?} pos {b:?}");
                                last = (a, b);
                            }
                        }
                    },
                )?;
            } else {
                program.launch(&self.sub.dev, self.sub.stream)?;
            }
            self.sub.sync()?;
            let stream = self.sub.new_stream()?;
            let g = Graph::capture(&self.sub.dev, stream, program);
            self.sub.destroy_stream(stream);
            *graph = Some(g?);
        } else {
            graph
                .as_ref()
                .unwrap()
                .replay(&self.sub.dev, self.sub.stream)?;
        }
        self.sub.sync()
    }

    /// `SN_SPEC_NANSCAN=1`: step the draft program one op at a time and name the first op that
    /// leaves a non-finite value in any activation buffer it can write.
    ///
    /// This exists because of what a NaN draft looks like from the outside: the program runs without
    /// faulting, the head is full of NaN, `sn_argmax_f32` never finds a new maximum, and the pinned
    /// sample slot still holds the **previous** token - which is the token the draft was fed. So "the
    /// draft proposes the token it was fed" is not a statement about the draft's judgement at all; it
    /// is the read-back of a stale slot. The op that first produced a NaN is the whole diagnosis, and
    /// no amount of reading the accept histogram can say it.
    fn scan_draft_nan(&mut self) -> Result<()> {
        const SCAN: usize = 4096; // elements of each watched buffer read back after every op
        let api = self.sub.dev.api;
        let base = self.bases.activations;
        let s = &self.slots;
        let qg_gate = s.qg + 4 * self.plan.hp.dims.n_q * 4; // the gate half of the `attn_q` row
        let watch: Vec<(&str, u64)> = [
            ("mtp_emb", s.mtp_emb),
            ("concat", s.concat),
            // The scan reads `SCAN` elements; `concat` is 2·d wide, so the hnorm half needs its own
            // entry or the half that `eh_proj` is most likely to get wrong is the half nobody looks at.
            ("concat_h", s.concat + 4 * s.d * 4),
            ("a", s.a),
            ("h", s.h),
            ("branch", s.branch),
            ("qg", s.qg),
            // Q occupies columns 0..n_q of the `attn_q` row and the gate the rest, so watching `qg`
            // alone says nothing about the half the gate norm reads.
            ("qg_gate", qg_gate),
            ("k", s.k),
            ("v", s.v),
            ("attn_out", s.attn_out),
            ("attn_gated", s.attn_gated),
            ("ffn_g", s.ffn_g),
            ("ffn_u", s.ffn_u),
            ("ffn_act", s.ffn_act),
            ("head", s.head),
            ("cos", s.cos),
            ("sin", s.sin),
        ]
        .into_iter()
        .map(|(n, o)| (n, base + o as u64))
        .collect();
        let p = self
            .draft
            .as_mut()
            .ok_or_else(|| Error::msg("no draft program"))?;
        // Before anything is launched: is any watched buffer *already* holding something implausible?
        // A value flagged after op N is only evidence about op N if the buffer was clean before the
        // program ran - the trunk's own programs write to most of these slots too.
        for (name, addr) in &watch {
            let v = crate::program::dump_f32(&api, *addr, SCAN);
            let pre = v
                .iter()
                .filter(|x| !x.is_finite() || x.abs() > IMPLAUSIBLE)
                .count();
            if pre != 0 {
                eprintln!(
                    "NANSCAN pre: {name} already holds {pre} implausible values, e.g. {:?}",
                    &v[..4.min(v.len())]
                );
            }
        }
        let labels: Vec<String> = p.program.ops().iter().map(|o| o.label.clone()).collect();
        // The arguments of the op that first produced the NaN, as the buffers they point at. Which
        // input was already bad, and whether the weight pointer is reading the tensor anyone thinks
        // it is, are the two questions this answers; nothing else in the trace can say them.
        let argv: Vec<Vec<crate::program::Arg>> = p
            .program
            .ops()
            .iter()
            .map(|o| match &o.kind {
                crate::program::OpKind::Kernel { args, .. } => args.clone(),
                _ => Vec::new(),
            })
            .collect();
        let wbase = self.bases.weights;
        let cbase = self.bases.caches;
        let mut seen: Vec<&str> = Vec::new();
        // An activation of a normed transformer is O(1..10²); 1e20 is as much a defect as a NaN, it
        // just does not say so. It is also what a wrong stride or the wrong half of a buffer looks
        // like, and the first `--draft` bug was of that kind, so the scan flags both.
        const IMPLAUSIBLE: f32 = 1e6;
        crate::program::stepped_launch(&self.sub.dev, self.sub.stream, &p.program, &mut |i| {
            for (name, addr) in &watch {
                if seen.iter().any(|n| n == name) {
                    continue;
                }
                let v = crate::program::dump_f32(&api, *addr, SCAN);
                let hit = v
                    .iter()
                    .position(|x| !x.is_finite() || x.abs() > IMPLAUSIBLE);
                if let Some(first) = hit {
                    let hits = v
                        .iter()
                        .filter(|x| !x.is_finite() || x.abs() > IMPLAUSIBLE)
                        .count();
                    eprintln!(
                        "NANSCAN {name} first {} at element {first} of {hits} after op {i} {}; values {:?}",
                        if v[first].is_finite() { "implausible value" } else { "non-finite value" },
                        labels.get(i).map(|s| s.as_str()).unwrap_or("?"),
                        &v[first.saturating_sub(2)..(first + 4).min(v.len())],
                    );
                    for k in i.saturating_sub(2)..=i {
                        for (j, arg) in argv
                            .get(k)
                            .map(|a| a.as_slice())
                            .unwrap_or(&[])
                            .iter()
                            .enumerate()
                        {
                            if let crate::program::Arg::Ptr(addr) = arg {
                                let addr = *addr;
                                let is_w = addr >= wbase && addr < wbase + self.weights_len as u64;
                                eprintln!(
                                    "NANSCAN   op {k} arg {j} {} {addr:#x}: floats {:?}",
                                    if is_w {
                                        "weights"
                                    } else if addr >= cbase {
                                        "caches"
                                    } else {
                                        "activations"
                                    },
                                    crate::program::dump_f32(&api, addr, 6),
                                );
                            }
                        }
                    }
                    seen.push(name);
                }
            }
        })?;
        self.sub.sync()?;
        eprintln!(
            "NANSCAN draft program: {} watched buffers went non-finite",
            seen.len()
        );
        Ok(())
    }

    /// Stage one draft step: the token id and position the MTP block consumes (row 0 of the chunk
    /// arrays, the same rows the verify program reads) and the **draft** meta row, whose length is
    /// the draft block's own cache length.
    fn stage_draft(&mut self, seq: usize, token: u32, pos: u32) -> Result<()> {
        self.sessions.append_mtp(seq, pos)?;
        let meta = self.sessions.mtp_meta_bytes();
        let p = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned slot"))?;
        let b = p.as_mut_bytes();
        b[prefill::PIN_PF_IDS..prefill::PIN_PF_IDS + 4].copy_from_slice(&token.to_le_bytes());
        b[prefill::PIN_PF_IDS + 4..prefill::PIN_PF_IDS + 8].copy_from_slice(&pos.to_le_bytes());
        b[decode::PIN_META_MTP..decode::PIN_META_MTP + meta.len()].copy_from_slice(&meta);
        Ok(())
    }

    /// The byte offset of one verify row's logits. Every `Slots` field is an arena **byte** offset
    /// (slots are reserved with `f32s(n) = n * 4`), so a logits row is `4 * vocab` bytes wide. Taking
    /// `row * vocab` instead reads from the middle of an earlier row - which is what made `--sp-check`
    /// report a worst-case NMSE of 9e-1 next to a token sequence that was identical, and left the
    /// logits half of that gate untrustworthy for two sessions.
    fn vlogits_row(&self, row: usize) -> usize {
        self.slots.vlogits + 4 * row * self.plan.hp.vocab
    }

    /// `SN_SPEC_TOPK=1`: read the draft's own logits back and name what it actually proposed, with
    /// the fed token and the magnitude of the `h` half it was given. "the draft proposes the token it
    /// was fed" has two very different causes - the draft program wrote nothing (the read-back is the
    /// *previous* sample, which is the fed token by construction), or it wrote a peaked distribution
    /// on the wrong token - and only the logits say which. One 1 MB read-back per draft step, under a
    /// debug switch, which is the price of not guessing.
    fn draft_topk(&self, fed: u32, pos: u32) -> Result<()> {
        let d = self.plan.hp.n_embd;
        let lg = self.read_f32(self.slots.head, self.plan.hp.vocab)?;
        let mut top: Vec<(f32, u32)> = lg.iter().enumerate().map(|(i, v)| (*v, i as u32)).collect();
        top.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        // The two halves of the concat the `eh_proj` consumed. Reading them after the draft program
        // ran (rather than the `h` row before it) is deliberate: the draft's own `rmsnorm attn`
        // overwrites `slots.h`, and `slots.concat` is the only place the front end's input survives.
        let e = self.read_f32(self.slots.concat, d)?;
        let hh = self.read_f32(self.slots.concat + 4 * d, d)?;
        let l2 = |v: &[f32]| -> f64 {
            v.iter()
                .map(|x| (*x as f64) * (*x as f64))
                .sum::<f64>()
                .sqrt()
        };
        eprintln!(
            "TOPK draft fed {fed} pos {pos}: top5 {} | max|logit| {:.3} flat {} | concat L2 enorm {:.4} hnorm {:.4}",
            top.iter().take(5).map(|(v, i)| format!("{i}:{v:.3}")).collect::<Vec<_>>().join(" "),
            lg.iter().fold(0f32, |m, v| m.max(v.abs())),
            lg.iter().all(|v| *v == lg[0]),
            l2(&e),
            l2(&hh),
        );
        Ok(())
    }

    /// The argmax the last verify left in pinned memory for row `r` (row 0 is at `PIN_SAMPLE`).
    fn sampled_row(&mut self, r: usize) -> Result<u32> {
        let o = decode::PIN_SAMPLE + 4 * r;
        let p = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned slot"))?;
        let b = p.as_mut_bytes();
        Ok(u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]))
    }

    /// Hand the MTP block the `h` it is fed (§2.8's `h_hidden`). It is the **normed** pre-head
    /// vector, not the raw residual: the reference's `t_h_nextn` is `build_norm(cur, output_norm)`
    /// (`src/models/qwen35.cpp`, `build_output`), and the MTP graph applies `hnorm` *on top of that*
    /// (`graph_mtp`: `h_norm = build_norm(h_embd, nextn.hnorm)`, then `concat(e_norm, h_norm)`).
    ///
    /// The trunk already produces exactly that vector for the head: the decode and prefill programs
    /// leave it in `slots.h` row 0, and a verify program writes one row per verified position. So this
    /// is a row copy inside `slots.h`, and for row 0 - every post-prefill handoff, and the common
    /// accept case - there is nothing to copy at all.
    ///
    /// Copying the raw `cur` row (which this did, and which the old comment argued for) hands the
    /// draft an h with `output_norm`'s per-channel gain missing: a plausible-looking draft with no
    /// acceptance, which is the exact failure mode Phase 9 was stuck in.
    fn handoff_hidden(&self, row: usize) -> Result<()> {
        if row == 0 {
            return Ok(());
        }
        let d = self.plan.hp.n_embd;
        let act = self.sub.activations()?;
        act.copy_dev(
            &self.sub.dev.api,
            self.sub.stream,
            self.slots.h,
            self.slots.h + 4 * d * row,
            4 * d,
        )
    }

    /// Roll the GDN state back to the snapshot boundary `slot`: two launches (the state regions, then
    /// the conv windows), each copying every GDN execution of one sequence in one pass. The
    /// destination is the slot the verify program wrote at that boundary; the source is the live
    /// region set. See `CacheLayout::gdn_live_stride` for why one launch per kind is enough.
    fn restore_gdn(&self, seq: usize, slot: usize) -> Result<()> {
        self.gdn_copy(seq, slot, false)
    }

    /// Move one sequence's whole GDN region set between the live cache and one snapshot slot, in
    /// either direction. `restore_gdn` (slot -> live) is Phase 9's rollback; the other direction is
    /// Phase 10.5's session snapshot, and it is the same two launches with the operands swapped —
    /// which is only true because `sn_gdn_copy_f32` takes a stride per side.
    fn gdn_copy(&self, seq: usize, slot: usize, to_snapshot: bool) -> Result<()> {
        let g = self
            .cache_layout
            .geom
            .as_ref()
            .ok_or_else(|| Error::msg("no cache geometry"))?;
        let n = self.cache_layout.gdn_exec.len();
        let base = self
            .cache_layout
            .state(self.cache_layout.gdn_exec[0], seq)? as u64;
        let stride = self.gdn_stride / 4; // the kernel strides in f32
        if std::env::var_os("SN_SPEC_DEBUG").is_some() {
            let g0 = self.cache_layout.geom.as_ref().unwrap();
            eprintln!("DBG restore_gdn seq {seq} slot {slot}: n_regions {} state_bytes {} conv_bytes {} live_stride {} (align {})", self.cache_layout.gdn_exec.len(), g0.state_bytes(), g0.conv_bytes(), self.gdn_stride, self.gdn_stride % 16);
            eprintln!(
                "DBG   src_state {} src_conv {} dst_state {} dst_conv {}",
                self.cache_layout
                    .state(self.cache_layout.gdn_exec[0], seq)
                    .unwrap(),
                self.cache_layout
                    .conv(self.cache_layout.gdn_exec[0], seq)
                    .unwrap(),
                self.cache_layout.snapshot_state(seq, slot).unwrap(),
                self.cache_layout.snapshot_conv(seq, slot).unwrap()
            );
        }
        let mut b = ProgramBuilder::new(&self.sub.dev);
        let k = self
            .reg
            .find("sn_gdn_copy_f32", &[], crate::kernels::DType::Any)
            .ok_or_else(|| Error::msg("sn_gdn_copy_f32 is not registered"))?;
        // One region kind per launch. The snapshot side is contiguous (`words`), the live side is
        // interleaved state/conv (`gdn_stride`); see `sn_gdn_copy_f32` for why both are needed.
        let copy = |b: &mut ProgramBuilder,
                    what: &str,
                    src: u64,
                    dst: u64,
                    words: usize,
                    contig_src: bool|
         -> Result<()> {
            b.kernel(
                &format!("gdn restore {what} s{seq}.slot{slot}"),
                k,
                ops::grid1d(words / 4),
                0,
                &[
                    crate::program::Arg::Ptr(self.bases.caches + dst),
                    crate::program::Arg::Ptr(self.bases.caches + src),
                    crate::program::Arg::U64(words as u64),
                    crate::program::Arg::I32(n as i32),
                    crate::program::Arg::U64(if contig_src { words } else { stride } as u64),
                    crate::program::Arg::U64(if contig_src { stride } else { words } as u64),
                ],
            )?;
            Ok(())
        };
        let (src_s, dst_s) = if to_snapshot {
            (base, self.cache_layout.snapshot_state(seq, slot)? as u64)
        } else {
            (self.cache_layout.snapshot_state(seq, slot)? as u64, base)
        };
        copy(
            &mut b,
            "state",
            src_s,
            dst_s,
            g.state_bytes() / 4,
            !to_snapshot,
        )?;
        let cbase = self.cache_layout.conv(self.cache_layout.gdn_exec[0], seq)? as u64;
        let (src_c, dst_c) = if to_snapshot {
            (cbase, self.cache_layout.snapshot_conv(seq, slot)? as u64)
        } else {
            (self.cache_layout.snapshot_conv(seq, slot)? as u64, cbase)
        };
        copy(
            &mut b,
            "conv",
            src_c,
            dst_c,
            g.conv_bytes() / 4,
            !to_snapshot,
        )?;
        let p = b.finish();
        p.launch(&self.sub.dev, self.sub.stream)?;
        self.sub.sync()
    }

    /// Prefill, then decode `n_new` tokens with the MTP block drafting `n_draft` tokens ahead and one
    /// trunk pass verifying the whole chain.
    ///
    /// Mirrors [`Engine::generate`] in every other respect: same prefill path, same greedy sampling
    /// inside the programs, same cache invariants. The token ids it returns are the same ids
    /// `generate` returns at the same seed — that is the gate, and `tests/phase9.rs` checks it
    /// token-for-token rather than by a similarity score.
    #[allow(clippy::too_many_arguments)] // (seq, prompt, n_new, chunk, accept, seed, row_logits, on_token)
    pub fn generate_spec(
        &mut self,
        seq: usize,
        prompt: &[u32],
        n_new: usize,
        chunk: usize,
        accept: Accept,
        seed: u64,
        row_logits: bool,
        mut on_token: impl FnMut(usize, u32, &[f32]),
    ) -> Result<(Vec<u32>, SpecStats)> {
        if self.n_draft == 0 {
            return Err(Error::msg(
                "generate_spec needs an engine opened with n_draft > 0",
            ));
        }
        let k = self.n_draft;
        let t = k + 1;
        self.spec_programs(seq)?;
        let mut st = SpecStats {
            hist: vec![0; k + 1],
            ..Default::default()
        };

        // ---- prefill, exactly the Phase 8 path ----------------------------------------
        self.prefill(seq, prompt, chunk)?;
        let mut out = vec![self.sampled()?];
        on_token(prompt.len(), out[0], &self.logits()?);
        // The first draft consumes the trunk hidden of the **last prompt token**, which is what the
        // prefill program's own head left in `slots.h` row 0: `h_hidden` is the normed vector, and the
        // head had to compute it to produce the logits. Nothing is copied, and nothing extra is computed.

        let vocab = self.plan.hp.vocab;
        let _ = seed; // see the note above `impl Engine`: no host-side sampler in this path yet.
        let mut emitted = 0usize;
        // `SN_SPEC_TIME=1`: where a cycle's wall clock actually goes. Every device phase in this
        // loop ends with a `sync` (`replay_spec`, `restore_gdn`), so a host clock around one of them
        // measures device time, not launch time; staging, the accept test and the emit loop are the
        // pure host work, and are timed separately so "per-cycle overhead" stops being a guess.
        let timing = std::env::var_os("SN_SPEC_TIME").is_some();
        let mut tm = SpecTiming::default();
        while emitted < n_new {
            let cyc = std::time::Instant::now();
            let p0 = (self.sessions.last_pos(seq) + 1) as u32; // position of the newest accepted token
            let l0 = self.sessions.len(seq);
            // ---- draft: K steps through the MTP block, each fed the previous step's output ----
            let mut drafts = Vec::with_capacity(k);
            let mut tok = *out.last().unwrap();
            let mut pos = p0;
            for j in 0..k {
                if pos as usize >= self.n_positions {
                    break;
                }
                if std::env::var_os("SN_SPEC_NODRAFT").is_some() {
                    // Debug bisect: stage the draft step exactly as the real path does (the MTP KV
                    // row is appended, the ids and positions are written) but never run the draft
                    // program, and feed a dummy token. That separates "the verify program is wrong"
                    // from "the draft program left something behind", and keeps the cache bookkeeping
                    // identical either way.
                    self.stage_draft(seq, tok, pos)?;
                    drafts.push(0);
                    pos += 1;
                    continue;
                }
                let ts = std::time::Instant::now();
                self.stage_draft(seq, tok, pos)?;
                if timing {
                    tm.stage += ts.elapsed().as_secs_f64() * 1e3;
                }
                if std::env::var_os("SN_SPEC_DEBUG").is_some() {
                    eprintln!(
                        "DBG cycle {n} draft j={j} pos {pos} l0 {l0} mtp_len {}",
                        self.sessions.mtp_len(seq),
                        n = st.cycles
                    );
                }
                let td = std::time::Instant::now();
                self.replay_spec(true, 0)?;
                if timing {
                    tm.draft += td.elapsed().as_secs_f64() * 1e3;
                    tm.draft_replays += 1;
                }
                if std::env::var_os("SN_SPEC_TOPK").is_some() {
                    self.draft_topk(tok, pos)?;
                }
                let dft = self.sampled()?;
                drafts.push(dft);
                // The next draft step's `h_hidden` is this step's own `t_h_nextn` - the reference
                // reads `llama_get_embeddings_nextn_ith(ctx_dft, …)`, which the MTP graph sets to the
                // **shared-head-normed** output (`graph_mtp`: `build_norm(cur, shared_head_norm)`
                // before `t_h_nextn`). The draft program already leaves exactly that vector in
                // `slots.h` row 0, where its next `hnorm` reads it, so a draft chain costs no copy.
                tok = dft;
                pos += 1;
            }
            let nd = drafts.len();
            if nd == 0 {
                return Err(Error::msg(format!(
                    "generate_spec: position {p0} is past the context this engine was built for"
                )));
            }
            st.drafted += nd;
            // ---- verify: the newest accepted token plus the drafts, one trunk pass --------------
            let ids: Vec<u32> = std::iter::once(*out.last().unwrap())
                .chain(drafts.iter().copied())
                .collect();
            let positions: Vec<u32> = (0..ids.len()).map(|i| p0 + i as u32).collect();
            let ts = std::time::Instant::now();
            self.stage_chunk(seq, &ids, &positions)?;
            if timing {
                tm.stage += ts.elapsed().as_secs_f64() * 1e3;
            }
            // The verify program published a GDN snapshot after token boundaries 0..nd-1. Record what
            // each means, so `Sessions::restore` is validating real facts and not a hope.
            for j in 0..nd {
                self.sessions
                    .note_snapshot(seq, j, l0 + j + 1, (p0 + j as u32) as i64)?;
            }
            let vi = self
                .verify
                .iter()
                .position(|p| p.seq == seq && p.t == t)
                .unwrap();
            if std::env::var_os("SN_SPEC_DEBUG").is_some() {
                eprintln!(
                    "DBG cycle {} verify t={t} ids {:?} pos {:?} l0 {l0}",
                    st.cycles, ids, positions
                );
            }
            let tv = std::time::Instant::now();
            self.replay_spec(false, vi)?;
            if timing {
                tm.verify += tv.elapsed().as_secs_f64() * 1e3;
            }

            // ---- accept ------------------------------------------------------------------
            let ta = std::time::Instant::now();
            let mut a = 0usize;
            while a < nd {
                let model = self.sampled_row(a)?;
                let dft = drafts[a];
                let ok = match accept {
                    Accept::Greedy => model == dft,
                    Accept::Typical { tau } => {
                        let lg = self.read_f32(self.vlogits_row(a), vocab)?;
                        typical_accept(&lg, dft as usize, tau)
                    }
                };
                if !ok {
                    break;
                }
                a += 1;
            }
            if timing {
                tm.accept += ta.elapsed().as_secs_f64() * 1e3;
            }
            st.cycles += 1;
            st.accepted += a;
            st.hist[a] += 1;
            // ---- rollback ----------------------------------------------------------------
            // KV length first (host), then the GDN state at the boundary that matches it (device).
            // Doing it in the other order leaves a state whose length no session claims, which is
            // exactly the "silently plausible" class of bug Phase 8 named.
            if std::env::var_os("SN_SPEC_DEBUG").is_some() {
                eprintln!("DBG cycle {} accepted {a}/{nd} -> rollback {a}", st.cycles);
            }
            if a < nd {
                st.rolled_back += 1;
                self.sessions.restore(seq, a)?;
                if std::env::var_os("SN_SPEC_NORESTORE").is_none() {
                    let tr = std::time::Instant::now();
                    self.restore_gdn(seq, a)?;
                    if timing {
                        tm.restore += tr.elapsed().as_secs_f64() * 1e3;
                        tm.restores += 1;
                    }
                }
            }
            // The draft rows for the rejected drafts describe tokens that are not in the sequence.
            self.sessions.truncate_mtp(seq, nd - a)?;
            // The next cycle's first draft needs the trunk hidden of the last accepted token: verify
            // row `a` is exactly that position.
            let th = std::time::Instant::now();
            self.handoff_hidden(a)?;
            if timing {
                tm.handoff += th.elapsed().as_secs_f64() * 1e3;
            }
            let te = std::time::Instant::now();

            // The verify row each emitted token came from. Draft `j` is accepted exactly when the
            // trunk's row `j` - the logits at the position *before* the draft token - picks it, so
            // row `j` is also the row whose logits the non-speculative path produces at that output
            // position. Row `j + 1` would be the logits *after* it, which is a different token. `--sp-check` reads them against the non-speculative path's
            // logits; the measurement path passes `row_logits = false` and pays nothing, because a
            // 1 MB read-back per emitted token is exactly the host traffic Phase 4 removed.
            for j in 0..a {
                let tk = drafts[j];
                let lg = if row_logits {
                    self.read_f32(self.vlogits_row(j), vocab)?
                } else {
                    Vec::new()
                };
                out.push(tk);
                on_token((p0 + 1 + j as u32) as usize, tk, &lg);
                emitted += 1;
            }
            let next = self.sampled_row(a)?;
            let lg = if row_logits {
                self.read_f32(self.vlogits_row(a), vocab)?
            } else {
                Vec::new()
            };
            out.push(next);
            on_token((p0 + 1 + a as u32) as usize, next, &lg);
            emitted += 1;
            if timing {
                tm.emit += te.elapsed().as_secs_f64() * 1e3;
                tm.total += cyc.elapsed().as_secs_f64() * 1e3;
                tm.cycles += 1;
            }
            if l0 == self.sessions.len(seq) && a == 0 && nd == 0 {
                return Err(Error::msg("generate_spec made no progress"));
            }
        }
        if timing {
            let draft_ops = self.draft.as_ref().map(|p| p.program.len()).unwrap_or(0);
            let verify_ops = self
                .verify
                .iter()
                .find(|p| p.seq == seq && p.t == t)
                .map(|p| p.program.len())
                .unwrap_or(0);
            eprintln!(
                "SN_SPEC_TIME programs: decode {} ops, draft {} ops, verify(t={}) {} ops",
                self.ops_for(seq),
                draft_ops,
                t,
                verify_ops
            );
            eprintln!("{tm}");
        }
        Ok((out, st))
    }
}

/// `SN_SPEC_TIME=1`: the wall time of one speculative cycle, split by phase. The point of this
/// struct is that "speculation costs per-cycle overhead" is a claim about a number, and until each
/// phase is timed it cannot be told apart from "the verify pass is just expensive".
#[derive(Default)]
struct SpecTiming {
    cycles: usize,
    /// One replay per draft step, so `draft / draft_replays` is ms per draft step.
    draft_replays: usize,
    restores: usize,
    draft: f64,
    verify: f64,
    restore: f64,
    stage: f64,
    accept: f64,
    handoff: f64,
    emit: f64,
    total: f64,
}

impl std::fmt::Display for SpecTiming {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let c = self.cycles.max(1) as f64;
        let per = |v: f64| v / c;
        let known = self.draft + self.verify + self.restore + self.stage + self.accept
            + self.handoff
            + self.emit;
        writeln!(
            f,
            "  {} cycles in {:.1} ms = {:.2} ms/cycle; per cycle: draft {:.2} ({} replays, {:.2} ms each), verify {:.2}, restore {:.2} ({} of {} cycles), stage {:.3}, accept {:.3}, handoff {:.3}, emit {:.3}, other {:.2}",
            self.cycles,
            self.total,
            per(self.total),
            per(self.draft),
            self.draft_replays,
            self.draft / self.draft_replays.max(1) as f64,
            per(self.verify),
            per(self.restore),
            self.restores,
            self.cycles,
            per(self.stage),
            per(self.accept),
            per(self.handoff),
            per(self.emit),
            per(self.total - known)
        )?;
        Ok(())
    }
}

/// Typical acceptance for one drafted token: is `d` inside the model distribution's typical set?
/// `|log p(d) - mean(log p)| <= tau * std(log p)`, with the statistics of the log-softmax taken
/// directly (no `exp`, so no underflow at 248 k vocabulary rows).
fn typical_accept(logits: &[f32], d: usize, tau: f32) -> bool {
    let n = logits.len();
    if d >= n || n == 0 {
        return false;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > mx {
            mx = v;
        }
    }
    // mean/std of (logits - max) is the same distribution shifted by a constant, so the standard
    // deviation is unchanged and the accept test is a difference of log-probabilities anyway.
    let (mut s, mut s2) = (0f64, 0f64);
    for &v in logits.iter() {
        let x = (v - mx) as f64;
        s += x;
        s2 += x * x;
    }
    let mean = s / n as f64;
    let var = (s2 / n as f64 - mean * mean).max(0.0);
    let std = var.sqrt();
    ((logits[d] - mx) as f64 - mean).abs() <= (tau as f64) * std
}

// ==============================================================================================
// Phase 10.5 · sessions: prefix reuse at a snapshot boundary, and `/state` save/restore.
//
// A served multi-turn chat re-sends the whole conversation every turn. Re-running prefill for the
// part that has not changed is the difference between a turn costing the previous conversation's
// length and costing the new message's — and for a hybrid model the two halves of "the prefix" are
// not interchangeable: the KV rows are only half the state, because the 42 GDN recurrences carry
// everything they have read so far in one live matrix each (§4.3). So reuse has exactly one legal
// shape here:
//
//   * the cache is rewound to a **snapshot boundary** — a length at which a GDN state copy exists
//     that pairs with the KV rows below it — and prefill runs for the tokens after it, never for a
//     prefix that was never snapshotted;
//   * `cache::Sessions::adopt`/`check_pair` stay the assertion that a half prefix is refused.
//
// One slot per sequence is reserved for this (the last one; Phase 9's draft boundaries own the
// others, which is why an engine that speculates needs `n_snap >= n_draft + 1`). The copy is the
// same two launches as the rollback, in the other direction: 92 MB of f32 per direction against a
// prefill that reads the 8.8 GB of weights for the same tokens.
//
// `/state` is the same two regions plus the lengths that make them meaningful, in one file with a
// header naming the model, the context and the layout version — because a state loaded against a
// different model or a different KV type is a wrong answer, not a slow one, and the only cure for a
// silent one is a check that fails loudly.
// ==============================================================================================

/// The file header's magic and version. `load_state` refuses anything else.
pub const STATE_MAGIC: &[u8; 4] = b"SNSV";
pub const STATE_VERSION: u32 = 1;

/// What a saved state has to agree with before it can be loaded. `model` is a hash of the checkpoint
/// identity (path, size, tensor count, architecture, vocab, trained context) — enough that loading a
/// state saved from a different file, or from the same file after a re-quant, fails loudly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateId {
    pub model: u64,
    pub n_ctx: u64,
    pub kv: String,
}

/// FNV-1a over the fields that change the meaning of a cache row.
pub fn state_id(
    path: &str,
    file_len: u64,
    n_tensors: usize,
    arch: &str,
    n_vocab: u64,
    n_ctx_train: u64,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for s in [path, arch] {
        for b in s.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    for v in [file_len, n_tensors as u64, n_vocab, n_ctx_train] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    }
    h
}

/// What one `/state` file held, as `load_state` reports it.
#[derive(Clone, Debug)]
pub struct StateInfo {
    pub len: usize,
    pub last_pos: i64,
    pub mtp_len: usize,
    pub bytes: usize,
    /// The ids the cache was built from. Part of the file on purpose: a loaded cache that the session
    /// cannot describe is a cache it will never reuse, and re-prefilling 32 k tokens to discover that
    /// is the exact cost `/state` exists to avoid.
    pub ids: Vec<u32>,
}

impl Engine {
    /// The snapshot slot the session mechanism owns: the last one. Phase 9 owns `0..n_draft`.
    pub fn session_slot(&self) -> Option<usize> {
        let n = self.cache_layout.geom.as_ref()?.n_snap;
        if n == 0 || n <= self.n_draft {
            return None;
        }
        Some(n - 1)
    }

    /// The second session slot, one boundary shallower than [`Engine::session_slot`], when the
    /// engine has room for two. Sessions use it for the *prompt* boundary (see
    /// [`Engine::take_session_snapshot`]) so a turn whose completion does not re-tokenize the way the
    /// template re-renders it still gets its whole prior prompt cached.
    pub fn session_slot_shallow(&self) -> Option<usize> {
        let n = self.cache_layout.geom.as_ref()?.n_snap;
        if n.saturating_sub(self.n_draft) < 2 {
            return None;
        }
        Some(n - 2)
    }

    /// Publish the host lengths into the pinned meta rows. Needed after anything that changes a
    /// length without staging a step (`rewind`, `load_state`).
    fn publish_meta(&mut self) -> Result<()> {
        let meta = self.sessions.meta_bytes();
        let p = self
            .sub
            .io_mut()
            .ok_or_else(|| Error::msg("no pinned slot"))?;
        p.as_mut_bytes()[decode::PIN_META..decode::PIN_META + meta.len()].copy_from_slice(&meta);
        Ok(())
    }

    /// Publish the current GDN state of one sequence into its session snapshot slot and record the
    /// boundary it pairs with. Call this when a request finishes: the next turn's prefix then costs
    /// a copy and a partial prefill instead of a full prefill.
    pub fn take_session_snapshot(&mut self, seq: usize) -> Result<usize> {
        let slot = match self.session_slot() {
            Some(s) => s,
            None => {
                return Err(Error::msg(
                    "session snapshots need n_snap > n_draft (an engine opened with --draft K needs --snap K+1)",
                ))
            }
        };
        let len = self.sessions.len(seq);
        if len == 0 {
            return Ok(0);
        }
        self.gdn_copy(seq, slot, true)?;
        let last = self.sessions.last_pos(seq);
        self.sessions.note_snapshot(seq, slot, len, last)?;
        Ok(len)
    }

    /// The boundary the sequence's session snapshot sits at, 0 when there is none.
    pub fn session_snapshot_len(&self, seq: usize) -> usize {
        match self.session_slot() {
            Some(slot) => self
                .sessions
                .snapshot_at(seq, slot)
                .map(|s| s.len)
                .unwrap_or(0),
            None => 0,
        }
    }

    /// [`Engine::take_session_snapshot`] at an explicit session slot — the deep one holds the end of
    /// the last turn, the shallow one the end of the last *prompt*.
    pub fn take_session_snapshot_at(&mut self, seq: usize, slot: usize) -> Result<usize> {
        if !self.is_session_slot(slot) {
            return Err(Error::msg(format!(
                "snapshot slot {slot} is not a session slot (sessions own {} of the {} slots; an engine opened with --draft K needs --snap K+2 to keep a prompt boundary as well as a turn boundary)",
                self.n_snap_slots(),
                self.n_snap_total()
            )));
        }
        let len = self.sessions.len(seq);
        if len == 0 {
            return Ok(0);
        }
        self.gdn_copy(seq, slot, true)?;
        let last = self.sessions.last_pos(seq);
        self.sessions.note_snapshot(seq, slot, len, last)?;
        Ok(len)
    }

    /// A slot `take_session_snapshot_at` will accept.
    fn is_session_slot(&self, slot: usize) -> bool {
        Some(slot) == self.session_slot() || Some(slot) == self.session_slot_shallow()
    }

    fn n_snap_slots(&self) -> usize {
        self.session_slot().map(|s| s + 1 - self.n_draft).unwrap_or(0)
    }

    fn n_snap_total(&self) -> usize {
        self.cache_layout
            .geom
            .as_ref()
            .map(|g| g.n_snap)
            .unwrap_or(0)
    }

    /// The boundary recorded at one session slot, 0 when there is none.
    pub fn session_snapshot_len_at(&self, seq: usize, slot: usize) -> usize {
        self.sessions
            .snapshot_at(seq, slot)
            .map(|s| s.len)
            .unwrap_or(0)
    }

    /// Reuse the cached prefix of `prompt` and prefill only what is new.
    ///
    /// `transcript` is every id this session has already put through the model (prompt plus what it
    /// generated), i.e. the ids the cache is known to hold. The reuse boundary is
    /// `min(session_snapshot_len, common_prefix(prompt, transcript))`, so a request that diverges
    /// before the snapshot re-prefills everything rather than re-entering the cache at a token that
    /// has no GDN state — the honest slow path, never a wrong answer. A prompt that is *shorter* than
    /// or equal to the snapshot cannot resume from it either (nothing is left to prefill, so nothing
    /// would produce the next token's logits) and also takes the full path.
    ///
    /// Returns how many prompt tokens the prefill skipped, which is what `usage.prompt_tokens_details.cached_tokens`
    /// and `timings.cache_n` report.
    pub fn reuse_prefix(
        &mut self,
        seq: usize,
        prompt: &[u32],
        transcript: &[u32],
        chunk: usize,
    ) -> Result<usize> {
        if prompt.is_empty() {
            return Err(Error::msg("reuse_prefix: an empty prompt"));
        }
        let common = prompt
            .iter()
            .zip(transcript.iter())
            .take_while(|(a, b)| a == b)
            .count();
        // Deepest boundary first, then the shallower one. The deep snapshot is the end of the last
        // turn, which the next prompt only matches when the template re-renders the assistant turn to
        // exactly the ids the model produced — re-tokenizing generated text does not reliably do that
        // (leading spaces especially). The shallow snapshot is the end of the last *prompt*, which the
        // next turn matches by construction, so a turn that fails the deep check still keeps its whole
        // prior context cached and prefills only the new turn.
        if std::env::var_os("SN_REUSE_DEBUG").is_some() {
            eprintln!(
                "reuse: seq {seq} prompt={} transcript={common} snapshot_lens={:?}",
                prompt.len(),
                (0..self.n_snap_total())
                    .map(|s| (s, self.session_snapshot_len_at(seq, s)))
                    .collect::<Vec<_>>()
            );
        }
        let mut slot = 0usize;
        let mut snap = 0usize;
        let mut order = vec![self.session_slot(), self.session_slot_shallow()];
        order.sort_unstable();
        order.dedup();
        for s in order.into_iter().rev().flatten() {
            let l = self.session_snapshot_len_at(seq, s);
            if l > 0 && l <= common && l < prompt.len() {
                slot = s;
                snap = l;
                break;
            }
        }
        let usable = snap;
        if usable == 0 {
            self.reset(seq)?;
            self.prefill(seq, prompt, chunk)?;
            return Ok(0);
        }
        if usable != snap {
            // The snapshot is behind the divergence point, so the KV rows it pairs with are the ones
            // the new prompt agrees with; if it were *ahead* we would be reading rows the new prompt
            // disagrees with, which is what the check above prevents.
            return Err(Error::msg(format!(
                "reuse_prefix: boundary {usable} is not the snapshot boundary {snap}"
            )));
        }
        self.gdn_copy(seq, slot, false)?;
        self.sessions.restore(seq, slot)?;
        self.publish_meta()?;
        self.prefill(seq, &prompt[usable..], chunk)?;
        Ok(usable)
    }

    /// Reuse and prefill for a prompt that carries a stable conversation prefix shorter than itself
    /// (`conversation_len`, from `sn_core::chat::render_conversation`): prefill to the boundary, take
    /// the session snapshot there, then prefill the generation opener.
    ///
    /// Stopping *at* the boundary is the whole point. GDN cannot be rewound to a length it never
    /// reached, so a boundary the next turn is guaranteed to agree with has to be a place this turn
    /// actually paused — and the end of a turn's prompt is not that place, because the next turn
    /// re-opens it (its last tokens are the opener for *this* answer, which a longer conversation
    /// carries in the middle instead).
    pub fn reuse_prefix_conversation(
        &mut self,
        seq: usize,
        prompt: &[u32],
        transcript: &[u32],
        chunk: usize,
        boundary: usize,
    ) -> Result<usize> {
        if boundary == 0 || boundary >= prompt.len() {
            return self.reuse_prefix(seq, prompt, transcript, chunk);
        }
        let t = transcript.len().min(boundary);
        let cached = self.reuse_prefix(seq, &prompt[..boundary], &transcript[..t], chunk)?;
        if let Some(slot) = self.session_slot_shallow() {
            self.take_session_snapshot_at(seq, slot)?;
        }
        self.prefill(seq, &prompt[boundary..], chunk)?;
        Ok(cached)
    }

    /// The regions one sequence's state consists of, as `(kind, offset, bytes)` in file order.
    fn state_regions(&self, seq: usize) -> Result<Vec<(&'static str, usize, usize)>> {
        let g = self
            .cache_layout
            .geom
            .as_ref()
            .ok_or_else(|| Error::msg("no cache geometry"))?;
        let len = self.sessions.len(seq);
        let mlen = self.sessions.mtp_len(seq);
        let row = g.kind.token_bytes(g.kv_values);
        let mut out = Vec::new();
        for &ex in &self.cache_layout.kv_exec {
            let is_mtp = self.cache_layout.mtp_exec.contains(&ex);
            let rows = if is_mtp { mlen } else { len };
            out.push(("kv", self.cache_layout.kv(ex, seq)?, rows * row));
        }
        for &ex in &self.cache_layout.gdn_exec {
            out.push(("state", self.cache_layout.state(ex, seq)?, g.state_bytes()));
            out.push(("conv", self.cache_layout.conv(ex, seq)?, g.conv_bytes()));
        }
        Ok(out)
    }

    /// Write one session's cache to a file: header, then every KV row the session has filled, then
    /// the GDN state and conv windows of every execution. Regions are streamed one at a time, so the
    /// host never holds a second copy of the whole cache.
    pub fn save_state(&self, seq: usize, path: &str, id: &StateId, ids: &[u32]) -> Result<usize> {
        use std::io::{BufWriter, Write as _};
        let g = self
            .cache_layout
            .geom
            .as_ref()
            .ok_or_else(|| Error::msg("no cache geometry"))?;
        if seq >= g.n_seq {
            return Err(Error::msg(format!(
                "save_state: sequence {seq} of {}",
                g.n_seq
            )));
        }
        let regions = self.state_regions(seq)?;
        let payload: usize = regions.iter().map(|(_, _, n)| *n).sum();
        let mut f = BufWriter::new(
            std::fs::File::create(path).map_err(|e| Error::msg(format!("{path}: {e}")))?,
        );
        let mut head: Vec<u8> = Vec::new();
        head.extend_from_slice(STATE_MAGIC);
        let put = |h: &mut Vec<u8>, v: u64| h.extend_from_slice(&v.to_le_bytes());
        put(&mut head, STATE_VERSION as u64);
        put(&mut head, id.model);
        put(&mut head, id.n_ctx);
        put(&mut head, g.n_ctx as u64);
        put(&mut head, seq as u64);
        put(&mut head, self.sessions.len(seq) as u64);
        head.extend_from_slice(&self.sessions.last_pos(seq).to_le_bytes());
        put(&mut head, self.sessions.mtp_len(seq) as u64);
        head.extend_from_slice(&self.sessions.mtp_last_pos(seq).to_le_bytes());
        put(&mut head, self.cache_layout.kv_exec.len() as u64);
        put(&mut head, self.cache_layout.gdn_exec.len() as u64);
        put(&mut head, g.kind.token_bytes(g.kv_values) as u64);
        put(&mut head, g.state_bytes() as u64);
        put(&mut head, g.conv_bytes() as u64);
        put(&mut head, payload as u64);
        put(&mut head, g.n_seq as u64);
        put(&mut head, ids.len() as u64);
        let mut kv = [b'?'; 8];
        let name = g.kind.name().as_bytes();
        kv[..name.len().min(8)].copy_from_slice(&name[..name.len().min(8)]);
        head.extend_from_slice(&kv);
        let header_len = head.len() as u64;
        put(&mut head, header_len);
        f.write_all(&head)
            .map_err(|e| Error::msg(format!("{path}: {e}")))?;
        let cache = self.sub.caches()?;
        let api = self.dev_api();
        let mut written = 0usize;
        for (_, off, n) in &regions {
            if *n == 0 {
                continue;
            }
            // 8 MiB at a time: a 32 k session's KV half is gigabytes, and holding it twice is not a
            // way to save it.
            const STEP: usize = 8 << 20;
            let mut at = 0usize;
            while at < *n {
                let take = STEP.min(*n - at);
                let bytes = cache.read(&api, off + at, take)?;
                f.write_all(&bytes)
                    .map_err(|e| Error::msg(format!("{path}: {e}")))?;
                at += take;
            }
            written += *n;
        }
        let mut idbuf: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for i in ids {
            idbuf.extend_from_slice(&i.to_le_bytes());
        }
        f.write_all(&idbuf).map_err(|e| Error::msg(format!("{path}: {e}")))?;
        written += idbuf.len();
        f.flush().map_err(|e| Error::msg(format!("{path}: {e}")))?;
        Ok(header_len as usize + written)
    }

    /// Load a session's cache from a file written by [`Self::save_state`]. A header that does not
    /// match this engine's model, context or KV type is an error naming what differed — the
    /// alternative is a plausible completion built from another model's KV, which no caller would
    /// ever trace back here.
    pub fn load_state(&mut self, seq: usize, path: &str, id: &StateId) -> Result<StateInfo> {
        use std::io::{BufReader, Read as _};
        let g = self
            .cache_layout
            .geom
            .as_ref()
            .ok_or_else(|| Error::msg("no cache geometry"))?
            .clone();
        let mut f = BufReader::new(
            std::fs::File::open(path).map_err(|e| Error::msg(format!("{path}: {e}")))?,
        );
        let mut head = vec![0u8; 4 + 16 * 8 + 8 + 8];
        f.read_exact(&mut head)
            .map_err(|e| Error::msg(format!("{path}: {e}")))?;
        let word =
            |i: usize| u64::from_le_bytes(head[4 + 8 * i..4 + 8 * i + 8].try_into().unwrap());
        let bad = |why: &str| Err(Error::msg(format!("{path}: refusing to load — {why}")));
        if &head[..4] != STATE_MAGIC {
            return bad("not a SuperNova state file (bad magic)");
        }
        if word(0) != STATE_VERSION as u64 {
            return bad(&format!(
                "state file version {} is not this engine's {STATE_VERSION}",
                word(0)
            ));
        }
        if word(1) != id.model {
            return bad(&format!(
                "the state was saved from a different checkpoint (model hash {:016x}, this one {:#016x})",
                word(1), id.model
            ));
        }
        let (want_ctx, file_ctx, file_seq) = (id.n_ctx, word(2), word(3) as usize);
        if want_ctx != file_ctx {
            return bad(&format!(
                "the state was saved with n_ctx {file_ctx}, this engine runs {want_ctx}"
            ));
        }
        if file_seq != seq {
            return bad(&format!(
                "the state is sequence {file_seq}, asked to load into sequence {seq}"
            ));
        }
        let (len, mtp_len) = (word(4) as usize, word(6) as usize);
        let last_pos = i64::from_le_bytes(head[4 + 5 * 8..4 + 6 * 8].try_into().unwrap());
        let mtp_last = i64::from_le_bytes(head[4 + 7 * 8..4 + 8 * 8].try_into().unwrap());
        if word(7) as usize != self.cache_layout.kv_exec.len()
            || word(8) as usize != self.cache_layout.gdn_exec.len()
        {
            return bad(&format!(
                "the state has {}/{} cache executions, this plan has {}/{}",
                word(7),
                word(8),
                self.cache_layout.kv_exec.len(),
                self.cache_layout.gdn_exec.len()
            ));
        }
        if word(9) as usize != g.kind.token_bytes(g.kv_values) {
            return bad(&format!(
                "the state's KV row is {} bytes, this engine's is {} ({})",
                word(9),
                g.kind.token_bytes(g.kv_values),
                g.kind.name()
            ));
        }
        if word(10) as usize != g.state_bytes() || word(11) as usize != g.conv_bytes() {
            return bad("the state's GDN regions are not this model's");
        }
        let payload = word(12) as usize + word(15) as usize * 4;
        if word(14) as usize != g.n_seq {
            return bad(&format!(
                "the state was taken on a {}-sequence engine, this one has {}",
                word(14),
                g.n_seq
            ));
        }
        let mut kind = [0u8; 8];
        kind.copy_from_slice(&head[4 + 15 * 8..4 + 15 * 8 + 8]);
        let saved_kind = String::from_utf8_lossy(&kind)
            .trim_end_matches('\0')
            .to_string();
        if saved_kind != g.kind.name() {
            return bad(&format!(
                "the state's KV type is {saved_kind}, this engine runs {}",
                g.kind.name()
            ));
        }
        if len > g.n_ctx || mtp_len > g.n_ctx {
            return bad(&format!(
                "the state holds {len}+{mtp_len} rows in a {} token region",
                g.n_ctx
            ));
        }
        let _ = word(13); // header length: fixed by the layout above, kept so a future v2 can vary it
        let regions = self.state_regions(seq)?;
        let n_ids = word(15) as usize;
        if n_ids > g.n_ctx {
            return bad(&format!("the file claims {n_ids} ids for a {} token window", g.n_ctx));
        }
        let mut id_bytes = vec![0u8; n_ids * 4];
        let expect: usize = regions.iter().map(|(_, _, n)| *n).sum::<usize>() + id_bytes.len();
        if expect != payload {
            return bad(&format!(
                "the state's payload is {payload} bytes, its lengths imply {expect}"
            ));
        }
        // Load region by region. The cache slab is written before any length changes, so a short read
        // leaves the session at its old state rather than half-loaded.
        {
            let cache = self.sub.caches()?;
            let api = self.dev_api();
            for (_, off, n) in &regions {
                if *n == 0 {
                    continue;
                }
                const STEP: usize = 8 << 20;
                let mut at = 0usize;
                let mut buf = vec![0u8; STEP.min(*n)];
                while at < *n {
                    let take = STEP.min(*n - at);
                    if buf.len() < take {
                        buf.resize(take, 0);
                    }
                    f.read_exact(&mut buf[..take])
                        .map_err(|e| Error::msg(format!("{path}: short read at {at}: {e}")))?;
                    cache.write(&api, off + at, &buf[..take])?;
                    at += take;
                }
            }
            if !id_bytes.is_empty() {
                f.read_exact(&mut id_bytes)
                    .map_err(|e| Error::msg(format!("{path}: short read in the ids: {e}")))?;
            }
        }
        let ids = id_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<u32>>();
        self.sessions.set_len(seq, len, last_pos)?;
        self.sessions.set_mtp_len(seq, mtp_len, mtp_last)?;
        // The loaded boundary is a snapshot boundary by construction (it is the length the file was
        // written at), so the next turn can resume from it without another copy.
        if let Some(slot) = self.session_slot() {
            if len > 0 {
                self.sessions.note_snapshot(seq, slot, len, last_pos)?;
            }
        }
        self.publish_meta()?;
        Ok(StateInfo {
            ids,
            len,
            last_pos,
            mtp_len,
            bytes: payload,
        })
    }
}
