//! sn-core — the SenseNova-Loop inference core.
//!
//! Dependency-free by design (Docs/design-plan.md §6): `std` only, kernel access through the
//! hand-written declarations in [`sys`], and (from Phase 3 on) HIP access through hand-written
//! bindings in the sibling `sn-hip` crate.
//!
//! Layering:
//! * [`gguf`]   — GGUF v2/v3 reader and writer (Phase 1)
//! * [`plan`]   — hyperparameters + the Loop/mHC execution plan (Phase 1)
//! * [`budget`] — byte accounting per token and the "will it fit" check (Phase 1)
//! * `numerics`, `forward` — the f32 reference forward (Phase 2)
//! * [`oracle`] — scalar oracles for the fused HIP kernels, one per kernel (Phase 4)
//! * [`paths`]  — finding `Docs/golden/**` and `target/hip/**` whatever directory the process runs from
//! * [`text`]   — UTF-8, Unicode classes, and the GPT-2 byte-space alphabet (Phase 10)
//! * [`vocab`]  — the GGUF vocabulary: pieces, kinds, specials (Phase 10)
//! * [`bpe`]    — the Qwen3.5 pre-tokenizer, the merge loop, id → bytes (Phase 10)
//! * [`json`]   — the hand-written JSON reader/writer the CLI and the server share (Phase 10.3)
//! * [`safetensors`] — a HF checkpoint directory: shard headers + one tensor at a time
//! * [`hf`]     — the AWQ → engine bridge: name map, metadata synthesis, `q4_ag128` re-encoding
//! * [`stop`]   — when a completion is over: EOS ids and stop sequences with prefix hold-back (10.4)
//! * [`sampler`] — what a request's sampling parameters mean, and the scalar oracle for the device
//!   sampler chain (10.4)

pub mod bpe;
pub mod budget;
pub mod dq;
pub mod error;
pub mod forward;
pub mod gguf;
pub mod chat;
pub mod config;
pub mod grammar;
pub mod hf;
pub mod json;
pub mod num;
pub mod oracle;
pub mod paths;
pub mod plan;
pub mod qtypes;
pub mod score;
pub mod sampler;
pub mod splice;
pub mod safetensors;
pub mod stop;
pub mod sys;
pub mod text;
pub mod unicode_tbl;
pub mod vocab;

pub use error::{Error, Result};
