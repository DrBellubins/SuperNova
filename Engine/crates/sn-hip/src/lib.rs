//! `sn-hip` - the ROCm/HIP substrate: one device, three slabs, one static program, one graph.
//!
//! This is Phase 3 of `Docs/design-plan.md` §7. What it owns:
//!
//! * [`hip`] - hand-written bindings over `libamdhip64` (`dlopen`/`dlsym`; no `hipcc`, no bindgen,
//!   no build script) and device discovery.
//! * [`arena`] - compile-time offsets, so no activation address is ever computed at run time.
//! * [`kernels`] - kernel images (offline fat binaries) and the `(name, shape, dtype)` registry.
//! * [`program`] - the `Op` list, the flat `--no-graph` launcher, and graph capture/replay.
//! * [`Substrate`] - the three single allocations (weights / activations / caches) and the pinned
//!   host slot a decode step writes its token id and position into.
//!
//! `unsafe` lives only in this crate (design-plan §6.1: "unsafe confined to sn-hip"), and every
//! `unsafe` block is explicit - the crate denies `unsafe_op_in_unsafe_fn`.

#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop)]

pub mod arena;
pub mod bench;
pub mod cache;
pub mod check;
pub mod decode;
pub mod driver;
pub mod generate;
pub mod gemm;
pub mod hip;
pub mod kernels;
pub mod mtp;
pub mod ops;
pub mod phase6;
pub mod prefill;
pub mod program;
pub mod sample;

use std::ffi::c_void;

pub use arena::{Arena, Layout, Slot};
pub use hip::{Device, DeviceInfo, HipApi};
pub use kernels::{DType, Key, Kernel, KernelRegistry};
pub use ops::{Kernels, BLOCK as KERNEL_BLOCK, GEMV_BLOCK};
pub use program::{Arg, Graph, Op, OpKind, Program, ProgramBuilder, Trace};

use sn_core::error::{Error, Result};
use sn_core::gguf::Gguf;

use hip::{check, CAPTURE_MODE_THREAD_LOCAL};

/// Record a kernel launch into a program. The pointers in `args` must already be resolved (from an
/// `arena::Arena` offset plus a slab base) - the whole point of P1 is that nothing here is looked
/// up at replay time.
#[macro_export]
macro_rules! launch {
    ($builder:expr, $label:expr, $kernel:expr, $grid:expr $(, $arg:expr)* $(,)?) => {
        $builder.kernel($label, &$kernel, $grid, 0u32, &[$($arg),*])
    };
}

/// One device allocation. `Drop` frees it; the substrate owns all of them, and there are exactly
/// three of them plus pinned host memory.
pub struct Slab {
    ptr: *mut c_void,
    len: usize,
    what: String,
    api: HipApi,
}

impl Slab {
    fn alloc(api: &HipApi, len: usize, what: &str) -> Result<Slab> {
        if len == 0 {
            return Err(Error::msg(format!("{what}: refusing to allocate a zero-length slab")));
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(
            &format!("hipMalloc({what})"),
            api.hipMalloc.unwrap()(&mut ptr, len),
            api,
        )
        .map_err(|e| Error::msg(format!("{e} - {what} asked for {} bytes", human(len))))?;
        Ok(Slab { ptr, len, what: what.to_string(), api: *api })
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Allocate a slab outside the substrate's three. The check harness uses it for the handful of
    /// tensors a stage check needs (the mHC routers) instead of uploading the whole 5.8 GB weight
    /// slab; the engine itself never calls this.
    pub fn new(api: &HipApi, len: usize, what: &str) -> Result<Slab> {
        Slab::alloc(api, len, what)
    }
    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn what(&self) -> &str {
        &self.what
    }

    /// `base + offset`, the address an arena `Slot` refers to.
    pub fn at(&self, offset: usize) -> Result<u64> {
        if offset >= self.len {
            return Err(Error::msg(format!(
                "{}: offset {offset} is past the end of a {} byte slab",
                self.what, self.len
            )));
        }
        Ok(self.addr() + offset as u64)
    }

    pub fn zero(&self, api: &HipApi) -> Result<()> {
        check("hipMemset", api.hipMemset.unwrap()(self.ptr, 0, self.len), api)
    }

    /// Zero `[offset, offset + len)` of the slab. The Phase 7 refinement `driver::Engine::reset`
    /// asked for: clearing one sequence's GDN regions must not touch the other sequences' bytes, and
    /// with `n_seq` sequences and 42 state regions a whole-slab `hipMemset` per reset is 88 MB per
    /// sequence per reset. Ranges are taken from `CacheLayout`, so they are the same offsets the
    /// compiled program bakes - there is no second map of the cache to keep in sync.
    pub fn clear_range(&self, api: &HipApi, offset: usize, len: usize) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        if offset + len > self.len {
            return Err(Error::msg(format!(
                "{}: clearing {len} bytes at {offset} overruns a {} byte slab",
                self.what, self.len
            )));
        }
        check(
            &format!("hipMemset({} {offset}..{})", self.what, offset + len),
            api.hipMemset.unwrap()(unsafe { (self.ptr as *mut u8).add(offset) } as *mut c_void, 0, len),
            api,
        )
    }

    /// Device-to-host. The Phase 6 forward needs it (read the logits, read the sampled token);
    /// until now every read-back lived privately inside the check harness.
    /// Device-to-device copy inside this slab. Two Phase 9 moves need it and neither is in a token
    /// loop: the GDN rollback (which is a captured kernel, not this) and handing the MTP block one row
    /// of `cur` as its `h_hidden` — 16 KB, addressed by a row index only the host knows after the
    /// accept test. A single `hipMemcpyAsync` per cycle; the alternative would be a per-row gather
    /// kernel for one value.
    pub fn copy_dev(&self, api: &HipApi, stream: *mut c_void, dst_offset: usize, src_offset: usize, len: usize) -> Result<()> {
        if dst_offset + len > self.len || src_offset + len > self.len {
            return Err(Error::msg(format!(
                "{}: copying {len} bytes from {src_offset} to {dst_offset} overruns a {} byte slab",
                self.what, self.len
            )));
        }
        check(
            &format!("hipMemcpyAsync({} d2d)", self.what),
            api.hipMemcpyAsync.unwrap()(
                (self.addr() + dst_offset as u64) as *mut c_void,
                (self.addr() + src_offset as u64) as *const c_void,
                len,
                hip::MEMCPY_DEVICE_TO_DEVICE,
                stream,
            ),
            api,
        )
    }

    pub fn read(&self, api: &HipApi, offset: usize, len: usize) -> Result<Vec<u8>> {
        if offset + len > self.len {
            return Err(Error::msg(format!(
                "{}: reading {len} bytes at {offset} overruns a {} byte slab",
                self.what, self.len
            )));
        }
        let mut raw = vec![0u8; len];
        check(
            &format!("hipMemcpy({} read)", self.what),
            api.hipMemcpy.unwrap()(
                raw.as_mut_ptr() as *mut c_void,
                (self.addr() + offset as u64) as *const c_void,
                len,
                hip::MEMCPY_DEVICE_TO_HOST,
            ),
            api,
        )?;
        Ok(raw)
    }

    pub fn write(&self, api: &HipApi, dst_offset: usize, src: &[u8]) -> Result<()> {
        if dst_offset + src.len() > self.len {
            return Err(Error::msg(format!(
                "{}: writing {} bytes at {dst_offset} overruns a {} byte slab",
                self.what,
                src.len(),
                self.len
            )));
        }
        check(
            &format!("hipMemcpy({})", self.what),
            api.hipMemcpy.unwrap()(
                (self.addr() + dst_offset as u64) as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                hip::MEMCPY_HOST_TO_DEVICE,
            ),
            api,
        )
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            check("hipFree", self.api.hipFree.unwrap()(self.ptr), &self.api).ok();
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Page-locked host memory. A decode step writes the next token id and position here; the captured
/// graph's first node copies it to the device, which is why no `hipMemcpy` ever appears in the loop.
pub struct Pinned {
    ptr: *mut c_void,
    len: usize,
    api: HipApi,
}

impl Pinned {
    pub fn alloc(api: &HipApi, len: usize) -> Result<Pinned> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check("hipHostMalloc", api.hipHostMalloc.unwrap()(&mut ptr, len, 0), api)?;
        Ok(Pinned { ptr, len, api: *api })
    }
    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        check("hipHostFree", self.api.hipHostFree.unwrap()(self.ptr), &self.api).ok();
    }
}

/// The device side of the engine: a device, a stream, and the three slabs.
pub struct Substrate {
    pub dev: Device,
    pub stream: *mut c_void,
    weights: Option<Slab>,
    activations: Option<Slab>,
    caches: Option<Slab>,
    io: Option<Pinned>,
    /// Where the GGUF tensor data section starts in the file; weights addresses are relative to it.
    data_start: u64,
    /// GGUF `offset` -> offset in the weight slab, for the tensors the repack moved. Empty when the
    /// slab is the data section verbatim (`upload_weights_raw`), which is the only case where an
    /// unmapped offset is the right answer.
    weight_map: std::collections::HashMap<u64, u64>,
    weights_padded: bool,
    /// The `SN_LOAD_TRACE=1` table from the last weight upload (empty unless it was asked for).
    load_report: String,
}

/// One row of the `SN_LOAD_TRACE=1` report: what one element type cost to stage and copy at open
/// time (`Docs/awq-plan.md` §9, risk 6). Grouped by element type rather than by tensor because that
/// is where the cost actually differs — the repack is a property of the encoding, not of the tensor.
#[derive(Default)]
struct LoadTrace {
    rows: Vec<(String, usize, usize, usize, f64)>, // (type, tensors, file B, device B, seconds)
}

impl LoadTrace {
    fn add(&mut self, ty: String, file_bytes: usize, dev_bytes: usize, secs: f64) {
        if let Some(r) = self.rows.iter_mut().find(|r| r.0 == ty) {
            r.1 += 1;
            r.2 += file_bytes;
            r.3 += dev_bytes;
            r.4 += secs;
        } else {
            self.rows.push((ty, 1, file_bytes, dev_bytes, secs));
        }
    }

    fn render(&self, path: &str, slab: usize) -> String {
        // Peak RSS from the kernel's own high-water mark, not a sampling estimate: the argument this
        // report exists to settle is whether streaming the repack per tensor keeps host memory flat.
        let rss = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .map(|kb| crate::human(kb.parse::<usize>().unwrap_or(0) * 1024))
            })
            .unwrap_or_else(|| "n/a".into());
        let mut out = format!("load trace ({path}):\n");
        let (mut tf, mut td, mut ts) = (0usize, 0usize, 0f64);
        for (ty, n, f, d, s) in &self.rows {
            out += &format!(
                "  {:<10} {:>4} tensors  {:>13} B file  {:>13} B device  {:>7.1} ms\n",
                ty,
                n,
                crate::human(*f),
                crate::human(*d),
                s * 1e3
            );
            tf += f;
            td += d;
            ts += s;
        }
        out += &format!(
            "  {:<10} {:>4}          {:>13} B file  {:>13} B device  {:>7.1} ms\n  slab {}  peak RSS {}\n",
            "total",
            self.rows.iter().map(|r| r.1).sum::<usize>(),
            crate::human(tf),
            crate::human(td),
            ts * 1e3,
            crate::human(slab),
            rss
        );
        out
    }
}

impl Substrate {
    /// Open the device and create the stream. Never panics without a GPU - it returns an error, so
    /// `sn` keeps working on a machine with no ROCm.
    pub fn open() -> Result<Substrate> {
        // Sleep instead of spin inside `hipStreamSynchronize` (design-plan §0 "decode CPU < 1 %").
        // The decode loop's *engine* work is a 12-byte pinned write and one graph launch; the CPU it
        // shows is the runtime's spin-wait for the 60 ms of GPU work it is waiting on. With the
        // default schedule that is ~90 % of a core doing nothing useful (`Docs/bench.md` §5.4); with
        // `hipDeviceScheduleBlockingSync` the thread blocks. `SN_SPIN=1` keeps the spinning behaviour
        // for the micro-benchmarks, where a spin is what makes a 3 us measurement trustworthy.
        if std::env::var("SN_SPIN").is_err() {
            let api = crate::hip::HipApi::load();
            if let Some(f) = api.hipSetDeviceFlags {
                // hipDeviceScheduleBlockingSync. An error here is not fatal: the worst case is the
                // old spinning behaviour.
                let _ = f(4u32);
            }
        }
        let dev = Device::open()?;
        let mut stream: *mut c_void = std::ptr::null_mut();
        check("hipStreamCreate", dev.api.hipStreamCreate.unwrap()(&mut stream), &dev.api)?;
        Ok(Substrate {
            dev,
            stream,
            weights: None,
            activations: None,
            caches: None,
            io: None,
            data_start: 0,
            weight_map: std::collections::HashMap::new(),
            weights_padded: false,
            load_report: String::new(),
        })
    }

    /// Upload the model: one allocation, and a copy per tensor into the **device layout** - the
    /// data section with every Q6_K tensor's super-blocks padded from 210 to 224 bytes
    /// (`sn-core::dq::Q6K_BLOCK_PADDED`, and one `q6k_pad`'s worth of reasoning behind it), and
    /// every `q4_ag128` tensor's blocks planed into nibble-and-header planes
    /// (`sn-core::dq::q4ag_split`, AWQ phase D).
    ///
    /// That is the Phase 5 finding the plan deferred to a "staging decision": at 210 bytes no
    /// vector load inside a Q6_K row is aligned, which held 1.97 GB of this checkpoint - including
    /// the 834 MB output head every decoded token reads - at 102-108 GB/s against Q4_K's 222-239
    /// (`Docs/bench.md` §3.2, §5.4). Padding costs 6.7 % of those bytes (+131 MB here) and breaks
    /// the "device address = base + GGUF offset" contract for everything after the first Q6_K
    /// tensor, so the mapping is kept here and `weights_addr` is the only way to ask.
    ///
    /// The `q4_ag128` planing is the same decision with the opposite cost: 67-byte blocks are never
    /// 4-byte aligned, but planes reorder the bytes instead of growing them, so the offsets below are
    /// unchanged and the map stays empty for those tensors. `Docs/awq-plan.md` §12D has the numbers.
    ///
    /// The alternative that was *not* taken: repacking on the device after a verbatim copy. It needs
    /// a second 2 GB pass over the slab at open time and a second resident copy; staging during the
    /// upload costs one host buffer the size of the largest Q6_K tensor and no extra device bytes.
    pub fn upload_weights(&mut self, g: &Gguf) -> Result<usize> {
        // `SN_LOAD_TRACE=1` (§9's load-time report, awq-plan risk 6): per-encoding bytes and ms, and
        // the process's peak RSS. Off by default, because it is a measurement instrument and it costs
        // a clock read per tensor.
        let trace = std::env::var("SN_LOAD_TRACE").is_ok();
        let mut rep = LoadTrace::default();
        let align = g.alignment.max(32);
        let data = g.data_section();
        // Pass 1: the device layout. Same order as the file, same alignment rule, Q6_K rows grown.
        let mut plan: Vec<(u64, u64, usize)> = Vec::new(); // (gguf offset, device offset, size)
        let mut cur = 0u64;
        let mut prev = 0u64;
        for t in g.tensors() {
            if t.offset < prev {
                return Err(Error::msg(format!(
                    "upload_weights: tensor {} has GGUF offset {}, before {} - the repack assumes the header lists tensors in ascending offset order",
                    t.name, t.offset, prev
                )));
            }
            prev = t.offset;
            let size = sn_core::dq::device_size(t);
            cur = cur.div_ceil(align) * align;
            plan.push((t.offset, cur, size));
            cur += size as u64;
        }
        let total = cur as usize;
        let slab = Slab::alloc(&self.dev.api, total.max(256), "weights")?;
        let base = slab.ptr() as *mut u8;
        let mut map = std::collections::HashMap::new();
        let api = &self.dev.api;
        // `g.tensors()` is in ascending-offset order and `plan` was built from it, so the two
        // iterators stay in step.
        for (t, (goff, doff, size)) in g.tensors().iter().zip(plan.iter()) {
            let src = &data[*goff as usize..*goff as usize + t.size as usize];
            let dst = unsafe { base.add(*doff as usize) } as *mut c_void;
            let t0 = std::time::Instant::now();
            if t.ty == sn_core::qtypes::ty::Q6_K {
                let mut pad = vec![0u8; *size];
                sn_core::dq::q6k_pad(src, &mut pad)?;
                check(
                    "hipMemcpy(weights q6_k padded)",
                    api.hipMemcpy.unwrap()(dst, pad.as_ptr() as *const c_void, *size, hip::MEMCPY_HOST_TO_DEVICE),
                    api,
                )?;
            } else if t.ty == sn_core::qtypes::ty::Q4_AG128 {
                // A permutation, not an expansion: `size` is `src.len()` here (`device_size` needs no
                // arm for this type), and the planed rows are what every `q4_ag128` kernel reads.
                let mut plane = vec![0u8; *size];
                sn_core::dq::q4ag_split(src, t.ne[0] as usize, &mut plane)?;
                check(
                    "hipMemcpy(weights q4_ag128 planed)",
                    api.hipMemcpy.unwrap()(dst, plane.as_ptr() as *const c_void, *size, hip::MEMCPY_HOST_TO_DEVICE),
                    api,
                )?;
            } else {
                check(
                    "hipMemcpy(weights)",
                    api.hipMemcpy.unwrap()(dst, src.as_ptr() as *const c_void, *size, hip::MEMCPY_HOST_TO_DEVICE),
                    api,
                )?;
            }
            if doff != goff {
                // One entry per moved tensor: 490 lookups at open time, none in a decode loop.
                map.insert(*goff, *doff);
            }
            if trace {
                rep.add(sn_core::qtypes::name(t.ty), t.size as usize, *size, t0.elapsed().as_secs_f64());
            }
        }
        if trace {
            self.load_report = rep.render(&g.path().to_string_lossy(), total);
        }
        self.data_start = g.data_start;
        let len = slab.len();
        self.weights = Some(slab);
        self.weight_map = map;
        self.weights_padded = true;
        Ok(len)
    }

    /// The `SN_LOAD_TRACE=1` report from the last [`Self::upload_weights`]; empty when the variable
    /// was not set. `sn run` prints it after its own one-line weight summary.
    pub fn load_report(&self) -> &str {
        &self.load_report
    }

    /// The Phase 3 contract: the data section verbatim, one allocation, one copy, every address
    /// `base + gguf offset`. Kept because the graph-replay gate and the Phase 3 test need a weight
    /// slab without a repack, and because it is the control that says whether the repack changed
    /// anything it should not have.
    pub fn upload_weights_raw(&mut self, g: &Gguf) -> Result<usize> {
        let data = g.data_section();
        let slab = Slab::alloc(&self.dev.api, data.len(), "weights")?;
        check(
            "hipMemcpy(weights)",
            self.dev.api.hipMemcpy.unwrap()(
                slab.ptr(),
                data.as_ptr() as *const c_void,
                data.len(),
                hip::MEMCPY_HOST_TO_DEVICE,
            ),
            &self.dev.api,
        )?;
        self.data_start = g.data_start;
        let len = slab.len();
        self.weights = Some(slab);
        self.weight_map.clear();
        self.weights_padded = false;
        Ok(len)
    }

    /// True when the weight slab stores Q6_K super-blocks padded (the engine's layout).
    pub fn weights_padded(&self) -> bool {
        self.weights_padded
    }

    /// The repack map: GGUF `offset` -> offset inside the weight slab. Tensors the repack did not
    /// move are absent, meaning identity. The decode compiler needs this (it bakes tensor addresses
    /// into the program), so it is public rather than private to `weights_addr`.
    pub fn weight_offsets(&self) -> &std::collections::HashMap<u64, u64> {
        &self.weight_map
    }

    /// The device address of a tensor given its GGUF `offset` field, through the repack map.
    pub fn weights_addr(&self, offset: u64) -> Result<u64> {
        let w = self.weights()?;
        let off = *self.weight_map.get(&offset).unwrap_or(&offset);
        w.at(off as usize)
    }

    pub fn weights(&self) -> Result<&Slab> {
        self.weights
            .as_ref()
            .ok_or_else(|| Error::msg("no weights have been uploaded to the device"))
    }

    /// Allocate just the activation slab (the graph gate and the Phase 3 tests use no caches).
    pub fn alloc_activations(&mut self, len: usize) -> Result<()> {
        let a = Slab::alloc(&self.dev.api, len, "activations")?;
        a.zero(&self.dev.api)?;
        self.activations = Some(a);
        Ok(())
    }

    /// Allocate the activation and cache slabs from a frozen layout.
    pub fn alloc_slabs(&mut self, layout: &mut Layout) -> Result<(usize, usize)> {
        let (act, cache) = layout.freeze();
        let a = Slab::alloc(&self.dev.api, act, "activations")?;
        let c = Slab::alloc(&self.dev.api, cache, "caches")?;
        a.zero(&self.dev.api)?;
        c.zero(&self.dev.api)?;
        self.activations = Some(a);
        self.caches = Some(c);
        Ok((act, cache))
    }

    pub fn activations(&self) -> Result<&Slab> {
        self.activations
            .as_ref()
            .ok_or_else(|| Error::msg("the activation slab has not been allocated"))
    }

    pub fn caches(&self) -> Result<&Slab> {
        self.caches
            .as_ref()
            .ok_or_else(|| Error::msg("the cache slab has not been allocated"))
    }

    /// The pinned host slot for token/pos input (`io_bytes` bytes).
    pub fn io(&mut self, io_bytes: usize) -> Result<u64> {
        if self.io.is_none() {
            self.io = Some(Pinned::alloc(&self.dev.api, io_bytes)?);
        }
        Ok(self.io.as_ref().unwrap().addr())
    }

    pub fn io_mut(&mut self) -> Option<&mut Pinned> {
        self.io.as_mut()
    }

    /// Free everything but the device and stream (used by the benchmark's teardown and by tests).
    pub fn release_slabs(&mut self) {
        self.weights = None;
        self.activations = None;
        self.caches = None;
        self.io = None;
    }

    pub fn sync(&self) -> Result<()> {
        check("hipStreamSynchronize", self.dev.api.hipStreamSynchronize.unwrap()(self.stream), &self.dev.api)
    }

    /// A private stream for capture (a capture must not share a stream with unrelated work).
    pub fn new_stream(&self) -> Result<*mut c_void> {
        let mut s: *mut c_void = std::ptr::null_mut();
        check("hipStreamCreate", self.dev.api.hipStreamCreate.unwrap()(&mut s), &self.dev.api)?;
        Ok(s)
    }

    pub fn destroy_stream(&self, stream: *mut c_void) {
        check("hipStreamDestroy", self.dev.api.hipStreamDestroy.unwrap()(stream), &self.dev.api).ok();
    }

    /// Begin/end a capture on `stream` without the `program` helper (used by tests that capture a
    /// hand-built sequence).
    pub fn capture_begin(&self, stream: *mut c_void) -> Result<()> {
        check("hipStreamBeginCapture", self.dev.api.hipStreamBeginCapture.unwrap()(stream, CAPTURE_MODE_THREAD_LOCAL), &self.dev.api)
    }

    pub fn free_device_memory(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        check("hipMemGetInfo", self.dev.api.hipMemGetInfo.unwrap()(&mut free, &mut total), &self.dev.api)?;
        Ok((free, total))
    }
}

impl Drop for Substrate {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            check("hipStreamDestroy", self.dev.api.hipStreamDestroy.unwrap()(self.stream), &self.dev.api).ok();
            self.stream = std::ptr::null_mut();
        }
    }
}

/// `1.23 GiB` style sizes for reports.
pub fn human(n: usize) -> String {
    format!("{:.3} GiB ({n} B)", n as f64 / (1024.0 * 1024.0 * 1024.0))
}
