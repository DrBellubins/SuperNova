//! Weights as the scalar reference reads them: rows of a stored matrix, dequantised to f32 on the
//! fly, or dot-producted against an f32 activation without materialising the row.
//!
//! The K-quant bit layouts are re-derived from the GGUF wire format (see the format notes on each
//! decoder). Nothing here is shared with the reference implementation's kernels — those may be read
//! only to confirm the format, and the layout constants here are the format, not an implementation.

use crate::gguf::{Gguf, TensorInfo};
use crate::qtypes::ty;
use crate::{Error, Result};

/// f16 → f32. Written out because `f16` is not in `core`.
#[inline]
/// Round an f32 to the nearest f16-representable value (round-to-nearest-even).
///
/// The reference's GEMM kernels feed f16 operands to its MMA units, so its projections carry an f16
/// operand error on every weight and activation. `sn ref --f16-weights / --f16-acts` reproduces that
/// to tell operand precision apart from a math error.
pub fn f16_round(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

/// Round an f32 to f16 bits (round-to-nearest-even). The kernel tests need the bits, not
/// the rounded f32, because they write real f16 buffers.
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127;
    let mant = b & 0x7F_FFFF;
    if exp == 128 {
        return sign | 0x7C00 | if mant != 0 { 0x200 } else { 0 };
    }
    if exp >= -14 {
        let m10 = mant >> 13;
        // the 13 discarded mantissa bits (`>>` binds tighter than `&`, hence the parens)
        let rest = mant & 0x1FFF;
        let round_up = rest > 0x1000 || (rest == 0x1000 && (m10 & 1) != 0);
        let mut e = exp + 15;
        let mut m = m10;
        if round_up {
            m += 1;
            if m == 0x400 {
                m = 0;
                e += 1;
            }
        }
        if e > 30 {
            return sign | 0x7C00; // overflow to infinity
        }
        return sign | (((e << 10) | m as i32) as u16);
    }
    if exp < -25 {
        return sign;
    }
    // subnormal half: value = m_half * 2^-24, so fold the hidden 1 in and shift
    // (m_half = (2^23 | mant) >> (-1 - exp), with exp in -25..=-15)
    let shift = (-1 - exp) as u32;
    let full = mant | (1 << 23);
    let m = full >> shift;
    let rest = full & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let round_up = rest > half || (rest == half && (m & 1) != 0);
    sign | ((m + round_up as u32) as u16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // subnormal: normalise by moving the leading one into the exponent
            let mut e = 0u32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e += 1;
            }
            // value = 2^-14 * man/1024 = 2^(-14-e) once `man << e` reaches the hidden bit
            let m = (m & 0x3FF) << 13;
            ((127 - 14 - e) << 23) | m | (sign << 31)
        }
    } else if exp == 0x1F {
        (0xFF << 23) | (man << 13) | (sign << 31)
    } else {
        ((exp + 127 - 15) << 23) | (man << 13) | (sign << 31)
    };
    f32::from_bits(bits)
}

/// Elements per K-quant super-block and bytes per super-block, for the types we can meet.
pub const QK_K: usize = 256;
pub const Q4K_BLOCK: usize = 144; // d:f16 dmin:f16 scales:12 qs:128
pub const Q6K_BLOCK: usize = 210; // ql:128 qh:64 sc:16 d:f16

// Field offsets inside a super-block (the format, not an implementation choice).
const Q4K_D: usize = 0;
const Q4K_DMIN: usize = 2;
const Q4K_SCALES: usize = 4;
const Q4K_QS: usize = 16;
pub const Q6K_QL: usize = 0;
pub const Q6K_QH: usize = 128;
pub const Q6K_SC: usize = 192;
pub const Q6K_D: usize = 208;

/// The Q6_K super-block stride the **device** weight slab uses: 224 bytes instead of 210.
///
/// Why the engine needs it (`Docs/bench.md` §3.2, §5.4): a super-block is 210 bytes, so rows of a
/// Q6_K matrix start at offsets that are only 2-byte aligned (210 % 16 == 2) and *no* vector load
/// inside one is aligned - unaligned vector loads on GCN are undefined, not checked (the first
/// attempt at this returned NMSE 4e16 instead of faulting). Q6_K therefore ran at 102-108 GB/s
/// where Q4_K reaches 222-239, and Q6_K is 1.97 GB of this checkpoint, including the 834 MB output
/// head that every decoded token reads. Padding each super-block to 224 B (16 * 14) leaves every
/// field at its existing offset and makes every super-block 16-byte aligned, so the kernel can load
/// `ql` as eight `uint4`s exactly like Q4_K loads `qs`. The cost is 6.7 % of the Q6_K bytes at
/// upload (+131 MB here) and one extra map from GGUF offset to slab offset, which `Substrate` keeps.
pub const Q6K_BLOCK_PADDED: usize = 224;

/// Bytes one Q6_K row occupies in the padded layout.
pub fn q6k_row_bytes_padded(ne0: usize) -> usize {
    ne0 / QK_K * Q6K_BLOCK_PADDED
}

/// Bytes a tensor occupies in the **device** weight slab. Identical to its GGUF `size` for every
/// type except Q6_K, whose super-blocks are stored padded. Both places that build a device weight
/// slab (`Substrate::upload_weights` for the engine, `gemm::upload_shapes` for the benches) size and
/// copy through this, so a slab and a map cannot disagree about where a row starts.
pub fn device_size(t: &TensorInfo) -> usize {
    if t.ty == ty::Q6_K {
        (t.n_elts() as usize / QK_K) * Q6K_BLOCK_PADDED
    } else {
        t.size as usize
    }
}

/// Expand a whole Q6_K tensor from 210-byte super-blocks to 224-byte ones: copy 210 bytes, advance
/// the destination by 224. Nothing is re-encoded, so `q6k_dequant`/`q6k_dot` read the padded form
/// unchanged, which is what makes the padded kernel checkable against the same scalar oracle.
pub fn q6k_pad(src: &[u8], dst: &mut [u8]) -> Result<usize> {
    if src.len() % Q6K_BLOCK != 0 {
        return Err(Error::msg(format!(
            "q6k_pad: {} bytes is not a whole number of 210-byte super-blocks",
            src.len()
        )));
    }
    let n = src.len() / Q6K_BLOCK;
    if dst.len() < n * Q6K_BLOCK_PADDED {
        return Err(Error::msg(format!("q6k_pad: destination needs {} bytes, has {}", n * Q6K_BLOCK_PADDED, dst.len())));
    }
    for (from, to) in src.chunks_exact(Q6K_BLOCK).zip(dst.chunks_exact_mut(Q6K_BLOCK_PADDED)) {
        to[..Q6K_BLOCK].copy_from_slice(from);
        to[Q6K_BLOCK..].fill(0);
    }
    Ok(n * Q6K_BLOCK_PADDED)
}

/// `q4_ag128` geometry: 128 k-contiguous weights per block, 67 B.
///
/// Layout (`Docs/awq-plan.md` §6, re-derived from the AWQ `gemm`/`row_major` packings measured in
/// §1.2 of that document — this is *not* a GGML type):
///
/// ```text
///   qs:    [u8; 64] at 0    128 unsigned 4-bit codes in k order, low nibble of byte i = element 2i
///   scale: f16     at 64    the checkpoint's own f16 scale, copied bit-for-bit
///   zp:    u8      at 66    zero point, unsigned 0..15 (never the GPTQ -2^(b-1) convention)
/// ```
///
/// `value = (q - zp) * scale`, so the block holds exactly the checkpoint's dequantised value: the
/// conversion never re-quantizes. The zero point is a whole byte rather than a packed half-byte on
/// purpose — saving half a byte per block would cost bit-twiddling in every kernel's inner loop.
pub const Q4AG_BLOCK: usize = 128;
pub const Q4AG_BYTES: usize = 67;
pub const Q4AG_QS: usize = 0;
pub const Q4AG_SCALE: usize = 64;
pub const Q4AG_ZP: usize = 66;

#[inline]
pub fn q4ag_scale_zp(blk: &[u8]) -> (f32, f32) {
    (
        f16_to_f32(u16::from_le_bytes([blk[Q4AG_SCALE], blk[Q4AG_SCALE + 1]])),
        blk[Q4AG_ZP] as f32,
    )
}

pub fn q4ag_dequant(blk: &[u8], out: &mut [f32]) {
    let (s, zp) = q4ag_scale_zp(blk);
    let qs = &blk[Q4AG_QS..Q4AG_QS + Q4AG_BLOCK / 2];
    for (i, o) in out.iter_mut().enumerate() {
        let q = if i & 1 == 0 { qs[i / 2] & 0xF } else { qs[i / 2] >> 4 };
        *o = (q as f32 - zp) * s;
    }
}

fn q4ag_dot(blk: &[u8], x: &[f32]) -> f32 {
    // sum_i (q_i - zp) * s * x_i = s * (sum_i q_i x_i - zp * sum_i x_i): the same f32 arithmetic a
    // materialised row would do, grouped per block.
    let (s, zp) = q4ag_scale_zp(blk);
    let qs = &blk[Q4AG_QS..Q4AG_QS + Q4AG_BLOCK / 2];
    let mut acc = 0f32;
    let mut xsum = 0f32;
    for (i, b) in qs.iter().enumerate() {
        acc += (b & 0xF) as f32 * x[2 * i] + (b >> 4) as f32 * x[2 * i + 1];
        xsum += x[2 * i] + x[2 * i + 1];
    }
    s * (acc - zp * xsum)
}

/// Encode 128 f32 weights into one `q4_ag128` block: an asymmetric min/max fit, the same shape as
/// AWQ's own (16 levels, an unsigned zero point, an f16 scale). `hf::convert` uses this for the MTP
/// block, which ships unquantized (`Docs/awq-plan.md` §10), and for nothing on the inference path.
///
/// Returns the largest absolute error it introduced, which `hf` reports.
pub fn q4ag_encode(src: &[f32], dst: &mut [u8]) -> f32 {
    assert_eq!(src.len(), Q4AG_BLOCK, "q4ag_encode takes exactly one block");
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for &v in src {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        lo = 0.0;
        hi = 0.0;
    }
    q4ag_encode_span(src, dst, lo, hi).0
}

/// The min/max fit applied to a **nominal** interval `[lo, hi]`, which for `q4ag_encode` is the
/// block's real span and for [`q4ag_encode_clip`] is a narrower one (that is what clipping means:
/// every value outside it lands on the end code). Splitting the fit out from the span measurement is
/// the whole difference between step E0 and step E1 of `Docs/custom-quant-plan.md` §2.
///
/// Returns `(largest |error| , sum of squared errors)` - the second is the quantity E1 minimises,
/// and it is reported for the same reason G0 exists: the encoder's own numbers bound the noise it
/// adds, they do not say what the model thinks of it.
fn q4ag_encode_span(src: &[f32], dst: &mut [u8], lo: f32, hi: f32) -> (f32, f64) {
    assert!(dst.len() >= Q4AG_BYTES);
    let mut scale = f16_round((hi - lo) / 15.0);
    // The levels this format can express are `{(q - zp) * scale}` with a 4-bit code and an *unsigned
    // integer* zero point, so the run of 16 levels is anchored on the lattice of multiples of
    // `scale` and its top is at most `15 * scale`. Min-max's ideal step, span / 15, is therefore not
    // always representable: any block whose maximum is positive needs a slightly larger step to fit
    // at all (`hi <= 15.5 * scale`), and using a step that is too small silently pushes the top codes
    // against the clamp - up to a whole step of error, and 3.7 % of a real checkpoint's elements past
    // half a step. Rounding the step *up* (never down, which would clip) fixes it: with the zero point
    // chosen as below, every element then lands within half a step by construction.
    let mut guard = 0u32;
    while hi - lo.min(0.0) > 14.5 * scale && guard < 4096 {
        scale = f16_to_f32(f32_to_f16(scale) + 1);
        guard += 1;
    }
    let _ = guard;
    dst[Q4AG_SCALE..Q4AG_SCALE + 2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
    dst[Q4AG_QS..Q4AG_QS + Q4AG_BLOCK / 2].fill(0);
    if scale == 0.0 {
        // A constant block encodes as all-zero codes with zp 0, so it dequantises to exactly 0. The
        // only constant blocks in this checkpoint are zero rows of the draft block's norms.
        dst[Q4AG_ZP] = 0;
        let e = src.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        return (e, f64::from(e) * f64::from(e) * src.len() as f64);
    }
    // The grid this format can represent is `{ (q - zp) * s }` with an *integer* zp: a code and the
    // zero point are the only facts the decoder has. Deriving the code from an unrounded `zpf` while
    // storing the rounded `zp` put the two on different origins and left up to half a step of
    // permanent offset on every element (3.7 % of a real block landed beyond half a step, worst
    // 0.654 - which is what the G1 gate measured as 97.5 % instead of 99.9 %). With `zp` an integer,
    // `round(v / s) + zp` is exactly `round(v / s + zp)`, so every element is within half a step.
    // `-zp * scale` is where the run of levels starts. Rounding `lo` to a multiple of the step keeps
    // the run's bottom within half a step of the block's minimum, and the loop above keeps the top
    // within reach; an unsigned zero point can only anchor the run at or below zero, which is the
    // format's one real geometric constraint (a block far from zero with a tiny span cannot be
    // represented at 4 bits, and `worst` says so rather than hiding it).
    let zp = (lo / -scale).round().clamp(0.0, 255.0) as u8;
    debug_assert!(zp == 0 || (lo / -scale - zp as f32).abs() <= 0.5);
    let mut worst = 0f32;
    let mut sse = 0f64;
    for (i, &v) in src.iter().enumerate() {
        let q = ((v / scale).round() + zp as f32).round().clamp(0.0, 15.0) as u8;
        if i & 1 == 0 {
            dst[Q4AG_QS + i / 2] = q;
        } else {
            dst[Q4AG_QS + i / 2] |= q << 4;
        }
        let got = (q as f32 - zp as f32) * scale;
        let e = (got - v).abs();
        if e > worst {
            worst = e;
        }
        sse += f64::from(e) * f64::from(e);
    }
    dst[Q4AG_ZP] = zp;
    (worst, sse)
}

/// Step **E1** of `Docs/custom-quant-plan.md` §2: the MSE-optimal clip search. E0 spends its 16 levels
/// on the block's extreme values, which is why one outlier sets the step for the other 127 elements;
/// here the run of levels is allowed to stop short of the span, the outliers land on the end code, and
/// the step gets finer. The search is a grid over how far short of each end it stops, and the
/// unclipped corner `(0, 0)` is E0 itself, so the chosen candidate can never have a larger sum of
/// squared errors than E0 - the claim is “E1 is better by construction on this objective”, and the
/// only question the gate asks is whether that objective is the one the model cares about.
///
/// `steps` is the grid per axis (so `steps * steps` candidates); 0 means [`CLIP_STEPS`]. Cost is
/// quadratic in `steps` and linear in the block, which is what the plan's “~10x encode time, still
/// minutes” pays for. Returns the worst absolute error of the block, exactly like [`q4ag_encode`], so
/// G0's bound check is the same check for both encoders.
pub const CLIP_STEPS: usize = 6;
/// How far either end may be clipped, as a fraction of the block's span. The search deliberately does
/// not go further: a block that would want more than this is one where a uniform 4-bit lattice is the
/// wrong format, and saying so is the point of a bounded search.
pub const CLIP_MAX: f32 = 0.30;

pub fn q4ag_encode_clip(src: &[f32], dst: &mut [u8], steps: usize) -> f32 {
    assert_eq!(src.len(), Q4AG_BLOCK, "q4ag_encode_clip takes exactly one block");
    assert!(dst.len() >= Q4AG_BYTES);
    let steps = (if steps == 0 { CLIP_STEPS } else { steps }).clamp(1, 32);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for &v in src {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return q4ag_encode(src, dst);
    }
    let span = hi - lo;
    let mut best = [0u8; Q4AG_BYTES];
    let (mut best_worst, mut best_sse) = (0f32, f64::INFINITY);
    let mut cand = [0u8; Q4AG_BYTES];
    for ci in 0..steps {
        let cl = (ci as f32 * CLIP_MAX) / steps as f32;
        for cj in 0..steps {
            let ch = (cj as f32 * CLIP_MAX) / steps as f32;
            let (worst, sse) = q4ag_encode_span(src, &mut cand, lo + cl * span, hi - ch * span);
            if sse < best_sse {
                (best_sse, best_worst, best) = (sse, worst, cand);
            }
        }
    }
    dst[..Q4AG_BYTES].copy_from_slice(&best);
    best_worst
}

// ---------------------------------------------------------------------------------------------
// The **device** layout of `q4_ag128` (AWQ phase D, `Docs/awq-plan.md` §12D)
//
// A file block is 67 B, so block `b` of a row sits at 67b and is 2-aligned at best — no vector load
// inside a row is aligned, exactly the Q6_K problem that `q6k_pad` answers by giving super-blocks a
// 224-byte *device* stride. Padding this type would cost bytes: 72 B per block (+7.5 %) for
// 8-alignment, 80 B (+19 %) for 16-alignment, and +19 % of the weight bytes is most of the
// §2.1 win the whole AWQ path is measured against.
//
// A permutation costs nothing. Per row, put all the nibble planes first and all the headers after:
//
// ```text
//   [ 64*nb bytes: block b's 64 nibble bytes at 64b ]
//   [  3*nb bytes: block b's header at 3b = scale:f16 LE, zp:u8 ]
// ```
//
// `row_bytes` stays `67*nb` and the tensor's byte count is unchanged, so `device_size`, the offset
// arithmetic in `upload_weights`, the plan model and `Tools/roofline.py`'s byte count never hear
// about it. Alignment falls out of the model's shapes: every `k` here is a multiple of 128, so the
// nibble plane (64nb = 2048/4096/6144 B) and the header plane (3nb) and every row start (67nb =
// 2144/4288/6432 B) are all 16-byte multiples, and with the 256-aligned slab offsets `upload_weights`
// uses, every load the kernel wants exists — a wavefront covers eight whole blocks (512 B) per
// iteration, the same pattern `sn_gemv_q4_k` uses.
//
// `Mat` and the CPU oracle keep reading the *file* layout; only the device bytes are planed. That is
// what makes `sn gpu dq` and `sn gpu gemm` the check they claim to be: planed bytes through the
// vector kernel vs wire bytes through `dq::Mat`, with `q4ag_split` as the one thing in between.
// ---------------------------------------------------------------------------------------------

/// Nibble bytes per `q4_ag128` block (the first plane of a device row).
pub const Q4AG_NIB: usize = Q4AG_BLOCK / 2;
/// Header bytes per block in the second plane: the f16 scale LE, then the zero point.
pub const Q4AG_HDR: usize = 3;

/// Bytes a `q4_ag128` row occupies in the file *and* on the device.
pub fn q4ag_row_bytes(row_elems: usize) -> usize {
    row_elems / Q4AG_BLOCK * Q4AG_BYTES
}

/// Rewrite a whole `q4_ag128` tensor from the file's 67-byte blocks into the planed device rows
/// above. A permutation: `dst` must be at least `src.len()` bytes and `q4ag_split` returns exactly
/// that, which is why `device_size` needs no arm for this type while `q6k_pad` does.
pub fn q4ag_split(src: &[u8], row_elems: usize, dst: &mut [u8]) -> Result<usize> {
    if row_elems == 0 || row_elems % Q4AG_BLOCK != 0 {
        return Err(Error::msg(format!(
            "q4ag_split: {row_elems} elements per row is not a whole number of {}-element blocks",
            Q4AG_BLOCK
        )));
    }
    let row_bytes = q4ag_row_bytes(row_elems);
    if src.len() % row_bytes != 0 {
        return Err(Error::msg(format!(
            "q4ag_split: {} bytes is not a whole number of {row_bytes}-byte rows ({row_elems} elements)",
            src.len()
        )));
    }
    if dst.len() < src.len() {
        return Err(Error::msg(format!(
            "q4ag_split: destination needs {} bytes, has {}",
            src.len(),
            dst.len()
        )));
    }
    let nb = row_elems / Q4AG_BLOCK;
    let nib = nb * Q4AG_NIB;
    for (from, to) in src.chunks_exact(row_bytes).zip(dst.chunks_exact_mut(row_bytes)) {
        for b in 0..nb {
            let blk = &from[b * Q4AG_BYTES..b * Q4AG_BYTES + Q4AG_BYTES];
            to[b * Q4AG_NIB..b * Q4AG_NIB + Q4AG_NIB].copy_from_slice(&blk[..Q4AG_NIB]);
            to[nib + b * Q4AG_HDR..nib + b * Q4AG_HDR + Q4AG_HDR].copy_from_slice(&blk[Q4AG_NIB..]);
        }
    }
    Ok(src.len())
}

/// A 2-D weight tensor in file layout: `ne0` input features contiguous, `ne1` output rows.
///
/// Row `j` starts at `j * row_bytes()`; for the K-quants a row is a whole number of super-blocks
/// for every weight shape this model contains (`ne0` is always a multiple of 256).
pub struct Mat<'a> {
    pub name: &'a str,
    pub ne0: usize,
    pub ne1: usize,
    pub ty: u32,
    data: &'a [u8],
}

impl<'a> Mat<'a> {
    pub fn of(g: &'a Gguf, t: &'a TensorInfo) -> Result<Mat<'a>> {
        if t.n_dims != 2 {
            return Err(Error::msg(format!(
                "{}: expected a 2-D weight, got {} dimensions",
                t.name, t.n_dims
            )));
        }
        if !crate::qtypes::supported_by_reference(t.ty) {
            return Err(Error::msg(format!(
                "{}: element type {} is not supported by the reference reader",
                t.name,
                crate::qtypes::name(t.ty)
            )));
        }
        let ne0 = t.ne[0] as usize;
        let ne1 = t.ne[1] as usize;
        let m = Mat {
            name: &t.name,
            ne0,
            ne1,
            ty: t.ty,
            data: g.tensor_data(t),
        };
        if m.row_bytes() * ne1 > m.data.len() {
            return Err(Error::msg(format!(
                "{}: row stride {} B x {ne1} rows exceeds the {} B stored",
                t.name,
                m.row_bytes(),
                m.data.len()
            )));
        }
        Ok(m)
    }

    /// Convenience for the forward: resolve a tensor by name and wrap it.
    pub fn by_name(g: &'a Gguf, name: &str) -> Result<Mat<'a>> {
        let t = g.tensor(name)?;
        Mat::of(g, t)
    }

    /// Bytes occupied by one output row.
    #[inline]
    pub fn row_bytes(&self) -> usize {
        match self.ty {
            ty::F32 => self.ne0 * 4,
            ty::F16 => self.ne0 * 2,
            ty::Q4_K => self.ne0 / QK_K * Q4K_BLOCK,
            ty::Q6_K => self.ne0 / QK_K * Q6K_BLOCK,
            ty::Q4_AG128 => self.ne0.div_ceil(Q4AG_BLOCK) * Q4AG_BYTES,
            _ => 0,
        }
    }

    /// The row as `f32` without copying, when the element type is `f32` (norms, routers, conv taps).
    #[inline]
    pub fn row_f32(&self, j: usize) -> Option<&'a [f32]> {
        if self.ty != ty::F32 {
            return None;
        }
        Some(f32_row(self.row(j)))
    }

    #[inline]
    fn row(&self, j: usize) -> &'a [u8] {
        let s = j * self.row_bytes();
        &self.data[s..s + self.row_bytes()]
    }

    /// `dot(row j, x)`, f32 accumulation, no temporary row.
    pub fn dot_row(&self, j: usize, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.ne0, "{}: dot with {} values, expected {}", self.name, x.len(), self.ne0);
        let r = self.row(j);
        match self.ty {
            ty::F32 => dot_f32(f32_row(r), x),
            ty::F16 => {
                let mut acc = [0f32; 4];
                for (i, h) in r.chunks_exact(2).enumerate() {
                    let w = f16_to_f32(u16::from_le_bytes([h[0], h[1]]));
                    acc[i & 3] += w * x[i];
                }
                (acc[0] + acc[1]) + (acc[2] + acc[3])
            }
            ty::Q4_K => {
                // Each block covers 256 consecutive inputs: zip the byte blocks with the matching
                // slices of `x`, otherwise every block dots against the first 256 values.
                let mut acc = 0f32;
                for (blk, xs) in r.chunks_exact(Q4K_BLOCK).zip(x.chunks_exact(QK_K)) {
                    acc += q4k_dot(blk, xs);
                }
                acc
            }
            ty::Q6_K => {
                let mut acc = 0f32;
                for (blk, xs) in r.chunks_exact(Q6K_BLOCK).zip(x.chunks_exact(QK_K)) {
                    acc += q6k_dot(blk, xs);
                }
                acc
            }
            ty::Q4_AG128 => {
                let mut acc = 0f32;
                for (blk, xs) in r.chunks_exact(Q4AG_BYTES).zip(x.chunks_exact(Q4AG_BLOCK)) {
                    acc += q4ag_dot(blk, xs);
                }
                acc
            }
            t => unreachable!("unsupported element type {t}"),
        }
    }

    /// `out[0..ne0] = row j` dequantised to f32.
    pub fn dequant_row(&self, j: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.ne0);
        let r = self.row(j);
        match self.ty {
            ty::F32 => out.copy_from_slice(f32_row(r)),
            ty::F16 => {
                for (o, h) in out.iter_mut().zip(r.chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes([h[0], h[1]]));
                }
            }
            ty::Q4_K => {
                for (blk, o) in r.chunks_exact(Q4K_BLOCK).zip(out.chunks_exact_mut(QK_K)) {
                    q4k_dequant(blk, o);
                }
            }
            ty::Q6_K => {
                for (blk, o) in r.chunks_exact(Q6K_BLOCK).zip(out.chunks_exact_mut(QK_K)) {
                    q6k_dequant(blk, o);
                }
            }
            ty::Q4_AG128 => {
                for (blk, o) in r.chunks_exact(Q4AG_BYTES).zip(out.chunks_exact_mut(Q4AG_BLOCK)) {
                    q4ag_dequant(blk, o);
                }
            }
            t => unreachable!("unsupported element type {t}"),
        }
    }

    /// `y = W x` for a single column. `y` must have `ne1` entries.
    /// Dot a row after rounding every multiplicand to f16. `x` is expected to have been rounded by
    /// the caller (`f16_round` is idempotent). Materialises the row, so this is a diagnostic path.
    pub fn dot_row_round(&self, j: usize, x: &[f32], row: &mut Vec<f32>) -> f32 {
        row.clear();
        row.resize(self.ne0, 0.0);
        self.dequant_row(j, row);
        let mut acc = [0f32; 4];
        for (i, &w) in row.iter().enumerate() {
            acc[i & 3] += f16_round(w) * x[i];
        }
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }

    pub fn gemv(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(y.len(), self.ne1, "{}: output length {}", self.name, y.len());
        for (j, out) in y.iter_mut().enumerate() {
            *out = self.dot_row(j, x);
        }
    }

    /// `y += W x`, used for split tensors that are applied as one logical matrix.
    pub fn gemv_add(&self, x: &[f32], y: &mut [f32], row_offset: usize) {
        for j in 0..self.ne1 {
            y[row_offset + j] += self.dot_row(j, x);
        }
    }

    /// `y = W x` with the output rows split across `threads` worker threads.
    ///
    /// The reference forward streams the whole checkpoint per token; a single-threaded scalar loop
    /// costs several seconds per token, which makes the Phase 2 gate take hours. The parallel form
    /// computes the same f32 sums (each worker owns whole output rows, so there is no shared
    /// accumulator and no reassociation of partial sums).
    pub fn gemv_par(&self, x: &[f32], y: &mut [f32], threads: usize) {
        assert_eq!(y.len(), self.ne1);
        let threads = threads.clamp(1, self.ne1.max(1));
        if threads == 1 {
            self.gemv(x, y);
            return;
        }
        let chunk = self.ne1.div_ceil(threads);
        std::thread::scope(|s| {
            // `chunks_mut` hands every worker a disjoint output range, so no two threads touch the
            // same accumulator and the sums are bit-identical to the serial path.
            for (t, ys) in y.chunks_mut(chunk).enumerate() {
                let lo = t * chunk;
                let m = &*self;
                let xs = &*x;
                s.spawn(move || {
                    for (k, out) in ys.iter_mut().enumerate() {
                        *out = m.dot_row(lo + k, xs);
                    }
                });
            }
        });
    }
}

#[inline]
fn f32_row(b: &[u8]) -> &[f32] {
    // SAFETY: tensor data is aligned to `general.alignment` (>= 32, checked by `Gguf::open`) and f32
    // rows are contiguous 4-byte units; length is a multiple of 4.
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

/// Four accumulators so the adds are independent; the compiler vectorises the body either way.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        acc[i & 7] += *x * *y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// Q4_K super-block layout (256 elements, 144 B):
/// `d: f16` at 0, `dmin: f16` at 2, `scales: [u8; 12]` at 4, `qs: [u8; 128]` at 16.
///
/// 8 sub-blocks of 32 elements. Sub-block `2k` holds the **low** nibbles of `qs[32k .. 32k+32]`,
/// sub-block `2k+1` the **high** nibbles of the same bytes. Scale/min for sub-block `j`:
/// `j < 4`: `sc = scales[j] & 63`, `mn = scales[j+4] & 63`;
/// `j >= 4`: `sc = (scales[j+4] & 15) | (scales[j-4] >> 6) << 4`,
///           `mn = (scales[j+4] >> 4) | (scales[j] >> 6) << 4`.
/// Value = `d*sc*q - dmin*mn`.
#[inline]
pub fn q4k_scale_min(scales: &[u8], j: usize) -> (u32, u32) {
    if j < 4 {
        ((scales[j] & 63) as u32, (scales[j + 4] & 63) as u32)
    } else {
        (
            ((scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)) as u32,
            ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)) as u32,
        )
    }
}

pub fn q4k_dequant(blk: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dm = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qs = &blk[16..144];
    for j in 0..8 {
        let (sc, mn) = q4k_scale_min(scales, j);
        let ds = d * sc as f32;
        let m = dm * mn as f32;
        let base = 32 * j;
        // Sub-blocks 2k and 2k+1 share the 32 bytes at qs[32k .. 32k+32]: 2k is the low nibbles,
        // 2k+1 the high nibbles of the same bytes.
        let bytes = (j / 2) * 32;
        let half = (j & 1) * 4;
        for i in 0..32 {
            let q = (qs[bytes + i] >> half) & 0xF;
            out[base + i] = ds * q as f32 - m;
        }
    }
}

fn q4k_dot(blk: &[u8], x: &[f32]) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([blk[Q4K_D], blk[Q4K_D + 1]]));
    let dm = f16_to_f32(u16::from_le_bytes([blk[Q4K_DMIN], blk[Q4K_DMIN + 1]]));
    let scales = &blk[Q4K_SCALES..Q4K_SCALES + 12];
    let qs = &blk[Q4K_QS..Q4K_QS + 128];
    let mut acc = 0f32;
    for j in 0..8 {
        let (sc, mn) = q4k_scale_min(scales, j);
        let ds = d * sc as f32;
        let m = dm * mn as f32;
        let base = 32 * j;
        let bytes = (j / 2) * 32;
        let half = (j & 1) * 4;
        let mut part = 0f32;
        for i in 0..32 {
            let q = (qs[bytes + i] >> half) & 0xF;
            part += q as f32 * x[base + i];
        }
        // sum_i (ds*q_i - m)*x_i = ds*sum(q_i*x_i) - m*sum(x_i)
        acc += ds * part - m * x[base..base + 32].iter().sum::<f32>();
    }
    acc
}

/// Q6_K super-block layout (256 elements, 210 B):
/// `ql: [u8; 128]` at 0 (low 6 bits: two nibbles per byte), `qh: [u8; 64]` at 128 (the top 2 bits
/// of each value, four values per byte), `sc: [i8; 16]` at 192, `d: f16` at 208.
///
/// Exactly: for each 128-element half-block, with `l` in 0..32, `is = l / 16`:
/// element `l`      = low nibble of `ql[l]`      | (`qh[l]` bits 0-1  << 4)
/// element `l+32`  = low nibble of `ql[l+32]`   | (`qh[l]` bits 2-3  << 4)
/// element `l+64`  = high nibble of `ql[l]`     | (`qh[l]` bits 4-5  << 4)
/// element `l+96`  = high nibble of `ql[l+32]`  | (`qh[l]` bits 6-7  << 4)
/// The 6-bit value is signed-biased: `q = v - 32`, and `value = d * sc[is + 2k] * q` for the four
/// groups in the order above. The 16 `sc` bytes are **signed** (i8), unlike the Q4_K scales.
/// Half-block 2 follows half-block 1 (`ql += 64, qh += 32, sc += 8`); `d: f16` is at offset 208.
#[inline]
fn q6k_value(ql: &[u8], qh: &[u8], l: usize, group: usize) -> i32 {
    let (byte, nib_hi) = if group == 0 || group == 2 { (l, group == 2) } else { (l + 32, group == 3) };
    let nib = if nib_hi { ql[byte] >> 4 } else { ql[byte] & 0xF };
    let hi = (qh[l] >> (2 * group)) & 0x3;
    (((hi as usize) << 4) | nib as usize) as i32 - 32
}

fn q6k_dequant(blk: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[Q6K_D], blk[Q6K_D + 1]]));
    for hb in 0..2 {
        let o = hb * 128;
        let ql = &blk[Q6K_QL + 64 * hb..Q6K_QL + 64 * hb + 64];
        let qh = &blk[Q6K_QH + 32 * hb..Q6K_QH + 32 * hb + 32];
        let sc = &blk[Q6K_SC + 8 * hb..Q6K_SC + 8 * hb + 8];
        for l in 0..32 {
            let is = l / 16;
            for g in 0..4 {
                let q = q6k_value(ql, qh, l, g);
                out[o + l + 32 * g] = d * sc[is + 2 * g] as i8 as f32 * q as f32;
            }
        }
    }
}

fn q6k_dot(blk: &[u8], x: &[f32]) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([blk[Q6K_D], blk[Q6K_D + 1]]));
    let mut acc = 0f32;
    for hb in 0..2 {
        let o = hb * 128;
        let ql = &blk[Q6K_QL + 64 * hb..Q6K_QL + 64 * hb + 64];
        let qh = &blk[Q6K_QH + 32 * hb..Q6K_QH + 32 * hb + 32];
        let sc = &blk[Q6K_SC + 8 * hb..Q6K_SC + 8 * hb + 8];
        for l in 0..32 {
            let is = l / 16;
            for g in 0..4 {
                let q = q6k_value(ql, qh, l, g);
                acc += d * sc[is + 2 * g] as i8 as f32 * q as f32 * x[o + l + 32 * g];
            }
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decodes_specials_and_normals() {
        assert_eq!(f16_to_f32(0), 0.0);
        assert_eq!(f16_to_f32(0x8000), -0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x2B01), 0.054_718_018); // a normal with a fraction: 2^-5 * (1 + 769/1024)
        assert_eq!(f16_to_f32(0x0001), 5.9604645e-8); // smallest subnormal
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7FFF).is_nan());
    }

    /// Hand-built Q4_K block. The encoder below re-states the format (it is written from the layout
    /// notes on `q4k_dequant`, not from that function), so a mismatch means one of the two has the
    /// nibble order, the sub-block order, or the 6-bit scale/min packing wrong.
    fn encode_q4k(d: f32, dmin: f32, sc: [u32; 8], mn: [u32; 8], nib: [u8; 256]) -> Vec<u8> {
        let mut b = vec![0u8; Q4K_BLOCK];
        let h = |v: f32| -> [u8; 2] {
            // f32 -> f16, exact for the small test values used here
            let bits = v.to_bits();
            let sign = ((bits >> 31) & 1) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let man = (bits & 0x7FFFFF) >> 13;
            ((sign << 15) | ((exp as u16) << 10) | man as u16).to_le_bytes()
        };
        b[0..2].copy_from_slice(&h(d));
        b[2..4].copy_from_slice(&h(dmin));
        // scales[0..4] hold sc[0..3] in their low 6 bits and the top 2 bits of sc[4..7] in bits 6-7;
        // scales[4..8] likewise hold mn[0..3] and the top 2 bits of mn[4..7]; scales[8..12] carry
        // the low nibbles of sc[4..7] and mn[4..7], one sub-block per byte.
        for j in 0..4 {
            b[Q4K_SCALES + j] = (sc[j] & 63) as u8 | (((sc[4 + j] >> 4) as u8 & 3) << 6);
            b[Q4K_SCALES + 4 + j] = (mn[j] & 63) as u8 | (((mn[4 + j] >> 4) as u8 & 3) << 6);
        }
        for k in 0..4 {
            b[Q4K_SCALES + 8 + k] = ((sc[4 + k] & 0xF) as u8) | (((mn[4 + k] & 0xF) as u8) << 4);
        }
        // Element order -> the format's nibble placement: sub-block s = i/32 lives in the bytes at
        // qs[32*(s/2) ..], even s in the low nibbles, odd s in the high nibbles of the same bytes.
        // (Index arithmetic is the point of this loop, so it stays a range loop.)
        #[allow(clippy::needless_range_loop)]
        for i in 0..256 {
            let sb = i / 32;
            let byte = 32 * (sb / 2) + (i % 32);
            b[Q4K_QS + byte] |= (nib[i] & 0xF) << (4 * (sb & 1));
        }
        b
    }

    #[test]
    fn q4k_block_decodes_to_the_format_equation() {
        // sub-block s occupies elements 32s..32s+32; odd sub-blocks are the high nibbles.
        let sc = [1u32, 2, 3, 4, 33, 48, 0, 7];
        let mn = [0u32, 1, 2, 3, 5, 61, 0, 2];
        let mut nib = [0u8; 256];
        for s in 0..8 {
            for i in 0..32 {
                nib[32 * s + i] = (s * 2 + (i % 3)) as u8 % 16;
            }
        }
        let blk = encode_q4k(0.5, 0.25, sc, mn, nib);

        let mut out = [0f32; QK_K];
        q4k_dequant(&blk, &mut out);
        for s in 0..8 {
            for i in 0..32 {
                let q = nib[32 * s + i] as f32;
                let want = 0.5 * sc[s] as f32 * q - 0.25 * mn[s] as f32;
                assert_eq!(
                    out[32 * s + i],
                    want,
                    "sub-block {s} element {i}: got {}, want {want}",
                    out[32 * s + i]
                );
            }
        }
        // The dot path must agree with the materialised one.
        let x: Vec<f32> = (0..QK_K).map(|i| (i as f32 - 128.0) * 0.01).collect();
        let direct = q4k_dot(&blk, &x);
        let want: f32 = out.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((direct - want).abs() < 1e-3 * want.abs().max(1.0), "{direct} vs {want}");
    }

    /// Hand-built Q6_K block, same idea: `value = d * sc[is + 2g] * (v - 32)`.
    /// Packs 256 six-bit codes (0..63, before the -32 bias) plus signed super-block scales into the
    /// 210-byte Q6_K layout: two half-blocks of 128 values, `ql` low nibbles, `qh` two high bits per
    /// value, `sc` as i8, `d` as f16 last. Written from the layout notes, so it fails if either the
    /// encoder or `q6k_dequant` has the nibble/high-bit packing wrong.
    fn encode_q6k(d_half: u16, sc: [i8; 16], code: &[u16; QK_K]) -> Vec<u8> {
        let mut blk = vec![0u8; Q6K_BLOCK];
        blk[Q6K_D..Q6K_D + 2].copy_from_slice(&d_half.to_le_bytes());
        for (i, v) in sc.iter().enumerate() {
            blk[Q6K_SC + i] = *v as u8;
        }
        for hb in 0..2 {
            let ql = Q6K_QL + 64 * hb;
            let qh = Q6K_QH + 32 * hb;
            for l in 0..32 {
                for g in 0..4 {
                    let c = code[hb * 128 + l + 32 * g];
                    blk[qh + l] |= ((c >> 4) as u8 & 0x3) << (2 * g);
                    let nib = (c & 0xF) as u8;
                    match g {
                        0 => blk[ql + l] |= nib,
                        1 => blk[ql + l + 32] |= nib,
                        2 => blk[ql + l] |= nib << 4,
                        _ => blk[ql + l + 32] |= nib << 4,
                    }
                }
            }
        }
        blk
    }

    #[test]
    fn q6k_block_decodes_to_the_format_equation() {
        const D_HALF: u16 = 0x3400; // f16 0.25
        let d = 0.25f32;
        let sc: [i8; 16] = [
            1, -1, 2, -2, 3, -3, 4, -4, 5, 5, -6, 7, -8, 9, 10, -11,
        ];
        let mut code = [0u16; QK_K];
        for hb in 0..2 {
            for l in 0..32 {
                for g in 0..4 {
                    code[hb * 128 + l + 32 * g] = ((l * 7 + g * 13 + hb * 5) % 64) as u16;
                }
            }
        }
        let enc = encode_q6k(D_HALF, sc, &code);
        let mut blk = vec![0u8; Q6K_BLOCK];
        blk.copy_from_slice(&enc);
        let mut out = [0f32; QK_K];
        q6k_dequant(&blk, &mut out);
        for hb in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                for g in 0..4 {
                    let idx = hb * 128 + l + 32 * g;
                    let want = d * sc[hb * 8 + is + 2 * g] as f32 * (code[idx] as f32 - 32.0);
                    assert_eq!(out[idx], want, "index {idx}");
                }
            }
        }
        let x: Vec<f32> = (0..QK_K).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
        let direct = q6k_dot(&blk, &x);
        let want: f32 = out.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (direct - want).abs() < 1e-3 * want.abs().max(1.0),
            "{direct} vs {want}"
        );
    }

    /// Every 256 elements of a row is a separate block, so the dot path has to advance through the
    /// activation block by block. Both K-quant dot kernels take a *block-sized* slice of `x`; passing
    /// the whole row instead silently dots every block against the first 256 inputs, which every
    /// projection in the forward would then get wrong while single-block tests still passed.
    #[test]
    fn quant_rows_dot_block_by_block_across_the_activation() {
        // Two blocks with deliberately different content, so a stale x slice cannot cancel out.
        let mut q4 = Vec::new();
        q4.extend(encode_q4k(
            0.25,
            0.0625,
            [1, 2, 3, 4, 5, 6, 7, 8],
            [0, 1, 0, 1, 0, 1, 0, 1],
            std::array::from_fn(|i| (i % 16) as u8),
        ));
        q4.extend(encode_q4k(
            0.5,
            0.0,
            [8, 7, 6, 5, 4, 3, 2, 1],
            [0; 8],
            std::array::from_fn(|i| (255 - i % 16) as u8),
        ));
        let mut q6 = Vec::new();
        let sc: [i8; 16] = [1, -1, 2, -2, 3, -3, 4, -4, 5, 5, -6, 7, -8, 9, 10, -11];
        let c0 = std::array::from_fn(|i| (((i as i32) * 7).rem_euclid(64)) as u16);
        let c1 = std::array::from_fn(|i| (63 - (i as i32) * 11).rem_euclid(64) as u16);
        q6.extend(encode_q6k(0x3400, sc, &c0));
        q6.extend(encode_q6k(0x3800, sc.map(|v| -v), &c1));

        for (ty, bytes) in [(ty::Q4_K, q4), (ty::Q6_K, q6)] {
            let m = Mat { name: "two-block-row", ne0: QK_K * 2, ne1: 1, ty, data: &bytes };
            let x: Vec<f32> = (0..QK_K * 2).map(|i| ((i % 23) as f32 - 11.0) * 0.125).collect();
            let mut want_row = vec![0f32; QK_K * 2];
            m.dequant_row(0, &mut want_row);
            let want: f32 = want_row.iter().zip(&x).map(|(a, b)| a * b).sum();
            let got = m.dot_row(0, &x);
            assert!(
                (got - want).abs() < 1e-3 * want.abs().max(1.0),
                "{ty} dot {got} vs dequantised {want}"
            );
            let mut y = [0f32; 1];
            m.gemv(&x, &mut y);
            assert_eq!(y[0], got);
            let mut y2 = [0f32; 1];
            m.gemv_par(&x, &mut y2, 2);
            assert_eq!(y2[0], got, "the parallel path must be bit-identical");
        }
    }

    /// Hand-built `q4_ag128` block: nibbles written straight from the layout notes, low nibble of
    /// byte i = element 2i, f16 scale at 64, unsigned zero point at 66.
    fn encode_q4ag(scale: u16, zp: u8, code: &[u8; Q4AG_BLOCK]) -> Vec<u8> {
        let mut blk = vec![0u8; Q4AG_BYTES];
        blk[Q4AG_SCALE..Q4AG_SCALE + 2].copy_from_slice(&scale.to_le_bytes());
        blk[Q4AG_ZP] = zp;
        for i in 0..Q4AG_BLOCK {
            blk[Q4AG_QS + i / 2] |= (code[i] & 0xF) << (4 * (i & 1));
        }
        blk
    }

    #[test]
    fn q4ag_block_decodes_to_the_format_equation() {
        let scale_bits: u16 = 0x2C00; // f16 0.03125
        let s = f16_to_f32(scale_bits);
        let zp: u8 = 11;
        let code = std::array::from_fn(|i| ((i * 7 + 3) % 16) as u8);
        let blk = encode_q4ag(scale_bits, zp, &code);
        assert_eq!(blk.len(), Q4AG_BYTES);

        let mut out = [0f32; Q4AG_BLOCK];
        q4ag_dequant(&blk, &mut out);
        for i in 0..Q4AG_BLOCK {
            let want = (code[i] as f32 - zp as f32) * s;
            assert_eq!(out[i], want, "element {i}");
        }
        // Zero points are unsigned and are subtracted *as written*: with zp = 0 every value is
        // q*s, and with zp = 15 every value is (q-15)*s. The GPTQ "minus 2^(b-1)" convention must
        // not be applied on top of that - awq-plan 1.2 measured it and found a +0.02 mean bias per
        // group, which is exactly this offset applied twice.
        let plain = encode_q4ag(scale_bits, 0, &code);
        let mut p = [0f32; Q4AG_BLOCK];
        q4ag_dequant(&plain, &mut p);
        assert_eq!(p[0], code[0] as f32 * s);
        assert!(p.iter().all(|v| *v >= 0.0));
        let high = encode_q4ag(scale_bits, 15, &code);
        let mut h = [0f32; Q4AG_BLOCK];
        q4ag_dequant(&high, &mut h);
        assert_eq!(h[0], (code[0] as f32 - 15.0) * s);
        assert!(h.iter().all(|v| *v <= 0.0));

        let x: Vec<f32> = (0..Q4AG_BLOCK).map(|i| ((i % 13) as f32 - 6.0) * 0.125).collect();
        let m = Mat { name: "one-block-row", ne0: Q4AG_BLOCK, ne1: 1, ty: ty::Q4_AG128, data: &blk };
        let got = m.dot_row(0, &x);
        let want: f32 = out.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!(
            (got - want).abs() < 1e-6 * want.abs().max(1.0),
            "q4ag dot {got} vs dequantised {want}"
        );
    }

    #[test]
    fn q4ag_rows_advance_block_by_block_and_size_at_67_bytes() {
        // Two blocks with different scales and zero points: a dot that kept re-using the first block
        // of `x`, or a row stride that was not 67 B per 128 weights, both fail here.
        let c0 = std::array::from_fn(|i| (i % 16) as u8);
        let c1 = std::array::from_fn(|i| (15 - i % 16) as u8);
        let mut bytes = encode_q4ag(0x2C00, 3, &c0);
        bytes.extend(encode_q4ag(0x3400, 15, &c1));
        let ne0 = Q4AG_BLOCK * 2;
        let m = Mat { name: "two-block-row", ne0, ne1: 3, ty: ty::Q4_AG128, data: &bytes };
        assert_eq!(m.row_bytes(), ne0 / Q4AG_BLOCK * Q4AG_BYTES);
        assert_eq!(bytes.len(), m.row_bytes());

        let x: Vec<f32> = (0..ne0).map(|i| ((i % 23) as f32 - 11.0) * 0.125).collect();
        let mut want_row = vec![0f32; ne0];
        m.dequant_row(0, &mut want_row);
        let want: f32 = want_row.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = m.dot_row(0, &x);
        assert!(
            (got - want).abs() < 1e-3 * want.abs().max(1.0),
            "q4ag two-block dot {got} vs {want}"
        );
    }

        #[test]
    fn q4_ag128_is_planed_for_the_device_without_growing_where_q6_k_grows() {
        // `Docs/awq-plan.md` §12D's alignment decision. Q6_K's device layout is a *padded* one:
        // `device_size` grows 210 to 224 per super-block. `q4_ag128`'s is a *permutation* (see the
        // `q4ag_split` note above): the byte count is unchanged, so `device_size` needs no arm — and
        // the row stride stays `67 * nb`, so a row addressing the device copy cannot drift. Both
        // halves of that are pinned here, next to the code that makes the Q6_K case real.
        for (n0, n1) in [(4096usize, 12288usize), (12288, 4096), (4096, 4096), (8192, 1024), (4096, 64)] {
            let mut ne = [1u64; 4];
            ne[0] = n0 as u64;
            ne[1] = n1 as u64;
            let size = n0 * n1 / Q4AG_BLOCK * Q4AG_BYTES;
            let t = TensorInfo { name: "blk.0.q4ag".into(), n_dims: 2, ne, ty: ty::Q4_AG128, offset: 0, size: size as u64, stride: size as u64 };
            assert_eq!(device_size(&t), size, "q4_ag128 must upload exactly what the file holds");
            assert_eq!(device_size(&t), t.size as usize);
            let data = vec![0u8; size];
            let m = Mat { name: &t.name, ne0: n0, ne1: n1, ty: ty::Q4_AG128, data: &data };
            assert_eq!(m.row_bytes() * n1, size, "row stride {}/128-block rows must tile the tensor exactly", n0 / Q4AG_BLOCK);

            // The permutation itself: every field of every block lands where the device kernels read
            // it, and no byte is lost or duplicated. `phase5.hip`'s row dots, `sn_dq_q4_ag` and the
            // row gathers all assume exactly this addressing; `sn gpu dq` compares the result against
            // this module's `q4ag_dequant`, so the repack is the one link the gate cannot fudge.
            let row_bytes = q4ag_row_bytes(n0);
            let nb = n0 / Q4AG_BLOCK;
            let mut src: Vec<u8> = Vec::with_capacity(size);
            for r in 0..n1 {
                for b in 0..nb {
                    // Distinguishable bytes: nibbles from a per-(row,block) ramp, scale and zp
                    // varying per block so a swapped field cannot pass.
                    for i in 0..Q4AG_NIB {
                        src.push((((r * 7 + b * 31 + i) % 251) as u8).wrapping_mul(3));
                    }
                    src.extend_from_slice(&0x3c00u16.wrapping_add(b as u16).to_le_bytes());
                    src.push((r * 3 + b) as u8 % 16);
                }
            }
            let mut dst = vec![0u8; size];
            assert_eq!(q4ag_split(&src, n0, &mut dst).unwrap(), size, "a permutation must not change the byte count");
            assert_ne!(src, dst, "the device layout is not the file layout, or the kernels would not need it");
            let mut src_sorted = src.clone();
            let mut dst_sorted = dst.clone();
            src_sorted.sort_unstable();
            dst_sorted.sort_unstable();
            assert_eq!(src_sorted, dst_sorted, "q4ag_split must move bytes, never create or drop them");
            for r in 0..n1 {
                for b in 0..nb {
                    let file = &src[r * row_bytes + b * Q4AG_BYTES..r * row_bytes + b * Q4AG_BYTES + Q4AG_BYTES];
                    let dev_row = r * row_bytes;
                    for i in 0..Q4AG_NIB {
                        assert_eq!(dst[dev_row + b * Q4AG_NIB + i], file[i], "row {r} block {b} nibble {i}");
                    }
                    let hb = dev_row + n0 / 2 + b * Q4AG_HDR;
                    assert_eq!(&dst[hb..hb + Q4AG_HDR], &file[Q4AG_NIB..], "row {r} block {b} header");
                }
            }
        }
        // The contrast, so the difference is not forgotten: Q6_K *is* repacked for the device.
        let mut ne = [1u64; 4];
        ne[0] = 4096;
        ne[1] = 12288;
        let q6 = TensorInfo { name: "blk.0.q6k".into(), n_dims: 2, ne, ty: ty::Q6_K, offset: 0, size: (4096 * 12288 / QK_K * Q6K_BLOCK) as u64, stride: 0 };
        assert_eq!(device_size(&q6), 4096 * 12288 / QK_K * Q6K_BLOCK_PADDED);
    }

    #[test]
    fn q4ag_encode_round_trips_within_half_a_step() {
        // The self-quant path (the MTP block, awq-plan §10). What matters is that the decoder sees
        // the encoder's own block, and that the error stays inside half a quantisation step.
        for seed in 0..40u32 {
            let mut s = seed.wrapping_mul(2654435761).wrapping_add(1013904223);
            let src: Vec<f32> = (0..Q4AG_BLOCK)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904);
                    (((s >> 9) as f32) / 8192.0) - 8.0
                })
                .collect();
            let mut blk = vec![0u8; Q4AG_BYTES];
            let err = q4ag_encode(&src, &mut blk);
            let mut back = [0f32; Q4AG_BLOCK];
            q4ag_dequant(&blk, &mut back);
            let s = f16_to_f32(u16::from_le_bytes([blk[Q4AG_SCALE], blk[Q4AG_SCALE + 1]]));
            assert!(s > 0.0, "seed {seed} produced a zero scale");
            assert!(blk[Q4AG_ZP] <= 15);
            let mut worst = 0f32;
            for i in 0..Q4AG_BLOCK {
                let e = (back[i] - src[i]).abs();
                if e > worst {
                    worst = e;
                }
            }
            assert!(
                worst <= err + 1e-6 && worst <= s * 0.75,
                "seed {seed}: worst {worst}, reported {err}, step {s}"
            );
        }
        // A constant (zero) block stays exactly zero.
        let z = [0.0f32; Q4AG_BLOCK];
        let mut blk = vec![0u8; Q4AG_BYTES];
        q4ag_encode(&z, &mut blk);
        let mut back = [0f32; Q4AG_BLOCK];
        q4ag_dequant(&blk, &mut back);
        assert!(back.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn row_strides_are_the_block_geometry() {
        let m = Mat {
            name: "t",
            ne0: 4096,
            ne1: 12288,
            ty: ty::Q4_K,
            data: &[],
        };
        assert_eq!(m.row_bytes(), 4096 * 144 / 256);
        let m6 = Mat { name: "t", ne0: 12288, ne1: 4096, ty: ty::Q6_K, data: &[] };
        assert_eq!(m6.row_bytes(), 12288 * 210 / 256);
        // 4.5 and 6.5625 bits per weight, as documented for the K-quants.
        assert_eq!((4096 * 144 / 256) * 8, 4096 * 9 / 2);
        assert_eq!((12288 * 210 / 256) * 16, 12288 * 105 / 8);
    }

    #[test]
    fn gemv_matches_the_dequantised_row_path() {
        // A small f32 matrix, wrapped without a file: build it from a byte slice.
        let w: Vec<f32> = (0..24).map(|i| i as f32 * 0.1 - 1.0).collect();
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let m = Mat { name: "t", ne0: 6, ne1: 4, ty: ty::F32, data: &bytes };
        let x: Vec<f32> = (0..6).map(|i| 1.0 + i as f32 * 0.5).collect();
        let mut y = [0f32; 4];
        m.gemv(&x, &mut y);
        let mut y2 = [0f32; 4];
        m.gemv_par(&x, &mut y2, 3);
        for j in 0..4 {
            let mut row = [0f32; 6];
            m.dequant_row(j, &mut row);
            let want: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!((y[j] - want).abs() < 1e-6);
            assert_eq!(y2[j], y[j]);
        }
    }
    #[test]
    fn f16_round_matches_the_reference_operand_precision() {
        // every finite, normal half must survive the round trip
        for h in 0u32..=0xFFFFu32 {
            let h = h as u16;
            if h & 0x7C00 == 0x7C00 {
                continue; // inf / nan
            }
            let x = f16_to_f32(h);
            assert_eq!(f32_to_f16(x), h, "half {h:#06x} = {x} did not round trip");
        }
        assert_eq!(f16_round(1.0 + 2f32.powi(-12)), 1.0); // below half an ulp
        assert!((f16_round(1.0 + 3.0 * 2f32.powi(-12)) - 1.0009_766).abs() < 1e-6);
        assert!(!f16_round(f32::NAN).is_finite());
        assert!(f16_round(70000.0).is_infinite());
        assert_eq!(f16_round(-0.0).to_bits(), (-0.0f32).to_bits());
        let tiny = f16_to_f32(0x0001);
        assert!((tiny - 5.9604645e-8).abs() < 1e-14);
        assert_eq!(f32_to_f16(tiny), 0x0001);
        assert_eq!(f16_round(1e-9), 0.0);
        // idempotence, and never further than half a half-ulp
        let mut s = 0x1234_5678u32;
        for _ in 0..5000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = ((s >> 8) as f32) / 4096.0;
            let r = f16_round(v);
            assert!((r - v).abs() <= v.abs() * 5e-4 + 6e-8, "{v} -> {r}");
            assert_eq!(f16_round(r).to_bits(), r.to_bits(), "{v} not idempotent");
        }
    }
}

#[cfg(test)]
mod roundtrip_tests {
    use super::*;

    /// `q4ag_encode` must round to nearest: every element of a block has to land within half a step
    /// of its own lattice point, and `Tools/orig-audit.py`'s G1 gate measures exactly that. If this
    /// ever fails, the 97.5 % (not 99.9 %) half-step fraction the gate reports is ours.
    #[test]
    fn q4ag_encode_rounds_to_nearest_within_half_a_step() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) * 2.0 - 1.0
        };
        let mut over = 0usize;
        let mut total = 0usize;
        let mut worst = 0.0f32;
        for t in 0..2000u32 {
            let mut blk = [0f32; Q4AG_BLOCK];
            for (i, v) in blk.iter_mut().enumerate() {
                // Mixed distributions, including degenerate (all equal) and tiny-span blocks.
                *v = match t % 4 {
                    0 => (i as f64 * 0.017).sin() as f32 * rnd() as f32,
                    1 => rnd() as f32,
                    2 => (rnd() as f32 - 0.5) * 1e-4,
                    _ => if i % 7 == 0 { 12.0 } else { 0.5 },
                };
            }
            let mut dst = [0u8; Q4AG_BYTES];
            q4ag_encode(&blk, &mut dst);
            let (s, _zp) = q4ag_scale_zp(&dst);
            assert!(s > 0.0 || blk.iter().all(|v| *v == blk[0]), "zero scale on a varied block");
            if s <= 0.0 {
                continue;
            }
            let mut out = [0f32; Q4AG_BLOCK];
            q4ag_dequant(&dst, &mut out);
            for (v, q) in blk.iter().zip(&out) {
                let e = (v - q).abs() / s;
                total += 1;
                worst = worst.max(e);
                if e > 0.5 + 1e-3 {
                    over += 1;
                }
            }
        }
        eprintln!("blocks 2000, elements {total}, over half a step: {over} ({:.3} %), worst {worst:.4} steps",
                  100.0 * over as f64 / total as f64);
        assert!(over == 0, "{over} of {total} elements sit more than half a step from the lattice");
    }

    /// Step E1's contract, in the one form that is checkable without a model:
    ///
    /// * it never loses on the objective it searches - the unclipped corner of the grid *is* E0, so
    ///   the chosen candidate's squared error is at most E0's, block by block, for every input;
    /// * it genuinely wins where E0 loses most - one outlier setting the step for 127 inliers;
    /// * it stays inside the arithmetic: no element moves further than its clip plus half a step,
    ///   which is [`Encoder::g0_bound_steps`]’s claim restated here at the block level;
    /// * and the error it reports is the error it made (G0 reads that number).
    #[test]
    fn q4ag_encode_clip_never_loses_on_squared_error_and_wins_on_outliers() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as f64 / u64::MAX as f64) * 2.0 - 1.0
        };
        let sse = |src: &[f32], blk: &[u8]| -> f64 {
            let mut out = [0f32; Q4AG_BLOCK];
            q4ag_dequant(blk, &mut out);
            src.iter().zip(&out).map(|(v, q)| (f64::from(*v - *q)).powi(2)).sum()
        };
        let max_abs = |src: &[f32], blk: &[u8]| -> f32 {
            let mut out = [0f32; Q4AG_BLOCK];
            q4ag_dequant(blk, &mut out);
            src.iter().zip(&out).map(|(v, q)| (v - q).abs()).fold(0.0f32, f32::max)
        };
        let steps_of = |src: &[f32], blk: &[u8]| -> f32 {
            let (s, _) = q4ag_scale_zp(blk);
            if s <= 0.0 {
                return 0.0;
            }
            max_abs(src, blk) / s
        };
        let (mut worse, mut total, mut gain_sum, mut worst_steps) = (0usize, 0usize, 0.0f64, 0.0f32);
        for t in 0..600u32 {
            let mut blk = [0f32; Q4AG_BLOCK];
            for (i, v) in blk.iter_mut().enumerate() {
                // The distributions a real weight matrix shows, plus the outlier case E1 exists for.
                *v = match t % 5 {
                    0 => (i as f64 * 0.11).sin() as f32 * rnd() as f32,
                    1 => rnd() as f32 * 0.02,
                    2 => (rnd() as f32 - 0.5) * 1e-4,
                    3 => if i % 31 == 0 { rnd() as f32 * 8.0 } else { rnd() as f32 * 0.02 },
                    _ => (i as f32 - 64.0) * 0.001,
                };
            }
            let mut a = [0u8; Q4AG_BYTES];
            let mut b = [0u8; Q4AG_BYTES];
            let e0 = q4ag_encode(&blk, &mut a);
            let e1 = q4ag_encode_clip(&blk, &mut b, 0);
            let (s0, s1) = (sse(&blk, &a), sse(&blk, &b));
            total += 1;
            if s1 > s0 * (1.0 + 1e-9) {
                worse += 1;
            }
            // The reported error is the error made, for both encoders (G0 reads that number).
            for (e, blk_out) in [(e0, &a), (e1, &b)] {
                let got = max_abs(&blk, blk_out);
                assert!(
                    (e - got).abs() <= got * 1e-6 + 1e-9,
                    "an encoder reported {e} where the round trip gives {got}"
                );
            }
            let ws = steps_of(&blk, &b);
            worst_steps = worst_steps.max(ws);
            if s0 > 0.0 {
                gain_sum += (s0 - s1) / s0.max(1e-30);
            }
        }
        assert_eq!(worse, 0, "{worse} of {total} blocks came out worse than min-max");
        // E1 must actually pay on outlier blocks: a mean fractional SSE gain over this mixture has to
        // be clearly positive, or the search is decoration.
        let gain = gain_sum / total as f64;
        eprintln!("{total} blocks: clip never loses; mean squared-error gain {gain:.4}");
        assert!(gain > 0.02, "the clip search gains nothing: {gain}");
        assert!(
            worst_steps <= 0.5 + 15.0 * CLIP_MAX + 1e-3,
            "a clipped element moved {worst_steps} steps, past the analytic bound"
        );

        // The named case, and the one that is **not**: a block whose 126 inliers are identical and
        // whose two outliers define the range is already near-optimal under min-max (the outliers land
        // on the end codes for free), so clipping cannot win there - I first wrote this test the other
        // way round, on that assumption. The case clipping is for is the one `Tools/clip-probe.py`
        // measures on real weights: a near-Gaussian block, where the extremes are only *slightly*
        // further out than the body and trimming them buys every element a finer step.
        let mut flat = [0.01f32; Q4AG_BLOCK];
        flat[7] = 6.0;
        flat[91] = -5.5;
        let mut a = [0u8; Q4AG_BYTES];
        let mut b = [0u8; Q4AG_BYTES];
        q4ag_encode(&flat, &mut a);
        q4ag_encode_clip(&flat, &mut b, 0);
        let (s0, s1) = (sse(&flat, &a), sse(&flat, &b));
        eprintln!("two-outlier block: min-max SSE {s0:.6}, clipped SSE {s1:.6}");
        assert!(s1 <= s0 * (1.0 + 1e-9), "clipping lost on the objective it searches: {s0} -> {s1}");

        let gauss = |i: usize| -> f32 {
            let u = |m: usize| (((i * 2654435761 + m * 40503) % 1009) as f32) / 1009.0 - 0.5;
            (u(1) + u(2) + u(3) + u(4)) * 0.6
        };
        let mut g = [0f32; Q4AG_BLOCK];
        for (i, v) in g.iter_mut().enumerate() {
            *v = gauss(i);
        }
        q4ag_encode(&g, &mut a);
        q4ag_encode_clip(&g, &mut b, 0);
        let (s0, s1) = (sse(&g, &a), sse(&g, &b));
        eprintln!("gaussian block: min-max SSE {s0:.6}, clipped SSE {s1:.6} ({} % off)",
                  100.0 * (1.0 - s1 / s0));
        assert!(s1 < s0 * 0.95, "clipping did not help the shape it is for: {s0} -> {s1}");
        // and it is the same block-level fact `Tools/clip-probe.py` reports per role: a wider run of
        // levels is a larger worst error, so the worst error must grow while the total shrinks.
        assert!(steps_of(&g, &b) > steps_of(&g, &a));
    }
}
