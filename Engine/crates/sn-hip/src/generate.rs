//! The generation loop every front end shares (design-plan §10.4 item 1).
//!
//! Before this module, "generate until the turn ends" existed in three places that each made up their
//! own answer: `sn run` stepped a fixed number of times, the golden checks stepped a fixed number of
//! times, and the served endpoints did not generate at all. Truncation on a stop string, and what to
//! do with the half of a stop string that arrives split across two tokens, are exactly the kind of
//! detail that diverges when it is written twice. So the rules live in [`sn_core::stop`] and the loop
//! that applies them lives here, generic over where the tokens come from.
//!
//! [`drive`] is the whole policy and touches no GPU: it takes a token source and a detokeniser, which
//! is what makes the stop behaviour testable without a card. [`generate`] is the engine-facing wrapper
//! that feeds it real decode steps.

use sn_core::sampler::Params;
use sn_core::stop::{End, Stop, Stream};

use crate::driver::Engine;
use crate::{Error, Result};

/// What `drive` calls the detokeniser through, and what a streaming front end calls its sink: the
/// whole generated span, every time it grows.
pub type Decode<'a> = &'a mut dyn FnMut(&[u32]) -> Vec<u8>;
/// The per-token sink of [`Engine::generate_cached_stream`].
pub type OnText<'a> = Option<&'a mut dyn FnMut(&[u8])>;

/// Why generation ended. Every request reports one, including the "ran out of budget" case: a client
/// that asked for 512 tokens and got 4 wants to know it stopped on EOS, not that something broke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// An end-of-turn token id was sampled. The id is kept in [`Outcome::ids`] (it belongs to the
    /// transcript) but never in the text.
    Eos,
    /// A stop sequence was found in the decoded text. The text ends before it; the ids that produced
    /// it are kept, because the next turn has to be able to re-create the cache.
    StopSequence,
    /// The token budget ran out first.
    MaxTokens,
    /// The token source ran dry (the KV window is full, or a scripted source ended).
    NoToken,
}

/// What one request produced.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The prompt ids followed by every generated id, EOS included. This is the transcript: feeding it
    /// back as a prompt reproduces the same cache state.
    pub ids: Vec<u32>,
    /// The text to show the user — stop text removed, nothing held back.
    pub text: Vec<u8>,
    /// The chosen token's log-probability per generated token, when the sampled path ran it (it is
    /// free there: the sampler writes it into pinned memory as it picks the token). Empty on the
    /// greedy path, which would mean reading the whole logits row back.
    pub logprobs: Vec<f32>,
    /// The staged `top_logprobs` pairs per generated token, in the order the sampler ranked them
    /// (best first), when the request asked for any. Empty otherwise — staging them is not free, so a
    /// request that does not ask for them does not pay for them.
    pub top_logprobs: Vec<Vec<(u32, f32)>>,
    pub reason: Reason,
    /// Host milliseconds spent building grammar masks (0 for an unconstrained request). Outside the
    /// graph by design, and the number "what does constraining cost" is answered with.
    pub mask_ms: f64,
    /// How many tokens the last mask allowed.
    pub allowed_last: usize,
}

/// Apply the stopping rules to a token source.
///
/// `step` is asked for the next token and answers `None` when it has none; `decode` maps the tokens
/// generated so far to the bytes they spell, which is how a stateful detokeniser is handled without
/// this loop knowing anything about it (the diff against what has already been decoded is what gets
/// pushed into the stream).
///
/// Two rules are worth naming, because they are the two that get got wrong:
///
/// * an end-of-turn id ends the turn **before** it is decoded, so a `<|im_end|>` that happens to
///   detokenise to text never reaches the user;
/// * a stop sequence that arrives split across tokens still truncates, because [`Stream`] holds back
///   any tail that could still become one until it either does or cannot.
pub fn drive(
    prompt: &[u32],
    max_tokens: usize,
    stop: &Stop,
    decode: Decode<'_>,
    step: &mut dyn FnMut(&[u32]) -> Option<u32>,
) -> Outcome {
    let mut ids = prompt.to_vec();
    let mut gen: Vec<u32> = Vec::new();
    let mut stream = Stream::new(&stop.sequences);
    let mut text = Vec::new();
    let logprobs = Vec::new(); // filled by `Engine::generate_request`, which is where the sampler runs
    let top_logprobs = Vec::new(); // ditto
    let mut decoded = 0usize;
    let mut reason = Reason::MaxTokens;

    while gen.len() < max_tokens {
        let Some(id) = step(&gen) else {
            reason = Reason::NoToken;
            break;
        };
        if stop.eos(id) {
            ids.push(id);
            reason = Reason::Eos;
            break;
        }
        gen.push(id);
        ids.push(id);
        let full = decode(&gen);
        // The detokeniser is asked for the whole span each time. That is quadratic in the completion
        // length, and it is deliberate: a per-token detokeniser with hand-rolled rollback is how a
        // stop string that straddles a token boundary gets missed. At the lengths a request runs
        // (hundreds of tokens) the byte work is noise next to the decode step; if it ever is not, the
        // fix belongs in `Bpe::decode`, not here.
        debug_assert!(
            full.len() >= decoded,
            "detokenising more ids produced fewer bytes"
        );
        stream.push(&full[decoded..]);
        decoded = full.len();
        text.extend(stream.drain());
        if stream.stopped() {
            reason = Reason::StopSequence;
            break;
        }
    }

    let (rest, end) = stream.finish();
    text.extend(rest);
    // `finish` reports the stream's own view. A stream that closed on a stop sequence says so even
    // when the loop also ran out of budget, because the stop is the more specific truth.
    if end == End::StopSequence {
        reason = Reason::StopSequence;
    }
    Outcome {
        ids,
        text,
        logprobs,
        top_logprobs,
        reason,
        mask_ms: 0.0,
        allowed_last: 0,
    }
}

/// A grammar constraining one request (design-plan §10.4 item 4). The state is the grammar's
/// derivative after the bytes of every accepted token, and the mask is the bitmap `sn_sample_prep`
/// honours — so a constrained request is an unconstrained one plus one pinned copy per step.
///
/// The state advances by the token's *piece*, not by its detokenised text: a piece is what the
/// vocabulary says the token is, and the mask was computed against exactly those bytes.
/// The most host time one request may spend building grammar masks before the engine gives up on
/// constraining it, cumulative across the request, in milliseconds. Ordinary grammars are far inside
/// it (the digits grammar measures ~8 ms/token against ~114 ms/token of decode); the budget exists for
/// the ones whose derivatives grow, which otherwise cost unbounded host time per token.
pub const MASK_BUDGET_MS: f64 = 4_000.0;

pub struct Constraint<'g> {
    grammar: &'g sn_core::grammar::Grammar,
    state: u32,
    /// Host time spent computing masks, in milliseconds: the number the "what does constraining cost"
    /// measurement reports, since it is host work outside the graph.
    pub mask_ms: f64,
    /// How many candidate tokens the last mask allowed.
    pub allowed: usize,
}

impl<'g> Constraint<'g> {
    pub fn new(grammar: &'g sn_core::grammar::Grammar) -> Constraint<'g> {
        Constraint {
            grammar,
            state: grammar.start(),
            mask_ms: 0.0,
            allowed: 0,
        }
    }

    pub fn state(&self) -> u32 {
        self.state
    }

    /// True when the grammar is satisfied: the point at which an end-of-turn token would be the legal
    /// way to finish.
    pub fn complete(&self) -> bool {
        self.grammar.complete(self.state)
    }

    /// The mask for the current state, over the checkpoint's vocabulary, in the bit-per-token layout
    /// [`crate::sample`] uploads (set = allowed).
    pub fn mask(&mut self, vocab: &sn_core::vocab::Vocab) -> Vec<u8> {
        let t0 = std::time::Instant::now();
        let n = vocab.n_vocab as usize;
        let pieces: Vec<&[u8]> = (0..n)
            .map(|i| vocab.piece(i as u32).unwrap_or(&[]))
            .collect();
        let m = self.grammar.mask(self.state, &pieces);
        self.allowed = (0..n).filter(|i| m[i >> 3] & (1 << (i & 7)) != 0).count();
        self.mask_ms += t0.elapsed().as_secs_f64() * 1e3;
        m
    }

    /// Advance past an accepted token. Returns false if the token was not legal — which means the mask
    /// failed to stop it, and the caller should treat that as an engine fault rather than a wrong token.
    pub fn accept(&mut self, piece: &[u8]) -> bool {
        match self.grammar.advance(self.state, piece) {
            Some(next) => {
                self.state = next;
                true
            }
            None => false,
        }
    }
}

impl Engine {
    /// Generate one request's completion on the current graph.
    ///
    /// `seq` is the session slot, `prompt` the already-tokenised prompt, `chunk` the prefill chunk
    /// size. When the sampler is enabled the request's `params` are staged per step (they live in
    /// pinned memory, so the captured graph is reused — design-plan §10.4's "no re-capture per
    /// request"); otherwise the greedy argmax path runs and `params` is ignored.
    ///
    /// `decode` turns the generated ids into bytes. It is a closure rather than a `&Bpe` so this
    /// function, and the stop behaviour above it, can be exercised without a vocabulary.
    // Seven positional arguments, in the order a request is thought about: where, what, how
    // far, with what, until when, how many, how to spell it.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_request(
        &mut self,
        seq: usize,
        prompt: &[u32],
        chunk: usize,
        params: &Params,
        stop: &Stop,
        max_tokens: usize,
        decode: Decode<'_>,
    ) -> Result<Outcome> {
        self.run(
            seq, prompt, chunk, params, stop, max_tokens, None, None, false, None, decode,
        )
    }

    /// The same request loop for a session whose cache already holds (part of) the prompt.
    ///
    /// [`Engine::reuse_prefix`] has already rewound the GDN state to the session's snapshot boundary
    /// and prefilled the tokens after it, so the cache is exactly where a plain `generate_request`
    /// would have left it after its own prefill — the last prompt token's argmax is already in the
    /// pinned slot. The only difference is that nothing is prefilled here: running prefill again would
    /// append the prompt a second time.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_cached(
        &mut self,
        seq: usize,
        prompt: &[u32],
        params: &Params,
        stop: &Stop,
        max_tokens: usize,
        decode: Decode<'_>,
    ) -> Result<Outcome> {
        self.run(
            seq, prompt, 0, params, stop, max_tokens, None, None, true, None, decode,
        )
    }

    /// A served request: the same generation, with the decoded span handed to `on_text` after every
    /// token. It is a wrapper around the detokeniser rather than a second loop on purpose — `drive`
    /// already detokenises the whole generated span each step to look for stop sequences, so a
    /// streaming front end pays one extra call to a function that already ran, and there is no second
    /// copy of "what has the model said so far" to get wrong.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_cached_stream(
        &mut self,
        seq: usize,
        prompt: &[u32],
        params: &Params,
        stop: &Stop,
        max_tokens: usize,
        grammar: Option<&mut Constraint>,
        vocab: Option<&sn_core::vocab::Vocab>,
        on_text: OnText<'_>,
        decode: Decode<'_>,
    ) -> Result<Outcome> {
        self.run(
            seq, prompt, 0, params, stop, max_tokens, grammar, vocab, true, on_text, decode,
        )
    }

    /// [`Engine::generate_cached`] with a grammar in front of the sampler.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_cached_constrained(
        &mut self,
        seq: usize,
        prompt: &[u32],
        params: &Params,
        stop: &Stop,
        max_tokens: usize,
        grammar: &mut Constraint,
        vocab: &sn_core::vocab::Vocab,
        decode: Decode<'_>,
    ) -> Result<Outcome> {
        self.run(
            seq,
            prompt,
            0,
            params,
            stop,
            max_tokens,
            Some(grammar),
            Some(vocab),
            true,
            None,
            decode,
        )
    }

    /// The same request loop with a grammar in front of the sampler: before each decode step the
    /// current state turns into a mask, the mask is uploaded to pinned memory, and the sampled chain
    /// kills the forbidden candidates inside the graph. This is the one place the "one launch, zero
    /// syncs" rule is relaxed (design-plan §10.4, the documented exception), and only for requests that
    /// ask for a grammar.
    ///
    /// The grammar implies the sampled program: an argmax cannot be steered by a mask it never consults,
    /// so `enable_sampler` must already have run.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_constrained(
        &mut self,
        seq: usize,
        prompt: &[u32],
        chunk: usize,
        params: &Params,
        stop: &Stop,
        max_tokens: usize,
        grammar: &mut Constraint,
        vocab: &sn_core::vocab::Vocab,
        decode: Decode<'_>,
    ) -> Result<Outcome> {
        self.run(
            seq,
            prompt,
            chunk,
            params,
            stop,
            max_tokens,
            Some(grammar),
            Some(vocab),
            false,
            None,
            decode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        seq: usize,
        prompt: &[u32],
        chunk: usize,
        params: &Params,
        stop: &Stop,
        max_tokens: usize,
        mut grammar: Option<&mut Constraint>,
        vocab: Option<&sn_core::vocab::Vocab>,
        prefilled: bool,
        mut on_text: OnText<'_>,
        decode: Decode<'_>,
    ) -> Result<Outcome> {
        if prompt.is_empty() {
            return Err(Error::msg(
                "generate: an empty prompt has nothing to condition on",
            ));
        }
        if grammar.is_some() && vocab.is_none() {
            return Err(Error::msg(
                "generate: a grammar needs the vocabulary to build a mask from",
            ));
        }
        let sampled = self.sampler_enabled();
        if grammar.is_some() && !sampled {
            return Err(Error::msg(
                "generate: a constrained request needs the sampled program (enable_sampler) — the greedy argmax never consults the mask",
            ));
        }
        if !prefilled {
            self.prefill(seq, prompt, chunk)?;
        }
        let mut next = self.sampled()?;
        let mut logprobs: Vec<f32> = Vec::new();
        let mut top: Vec<Vec<(u32, f32)>> = Vec::new();
        let mut err: Option<Error> = None;
        let mut step = |gen: &[u32]| -> Option<u32> {
            let id = next;
            // Prefill wrote positions 0..prompt.len()-1, and `gen` is what the decode loop has fed in
            // so far, so the token being fed now goes at prompt.len() + gen.len(). One less than that
            // is "append position 4 after 4", which the append-only cache rightly refuses.
            let pos = (prompt.len() + gen.len()) as u32;
            let run = (|| -> Result<u32> {
                if sampled {
                    let mask_on = grammar.is_some();
                    if let (Some(g), Some(v)) = (&mut grammar, vocab) {
                        let m = g.mask(v);
                        // A cumulative cap, checked here rather than at the request's start: the honest
                        // measure of what a grammar costs is what it has cost so far, because a grammar
                        // whose derivatives grow gets more expensive every step. Without this, the
                        // schema path's repeated-pair defect turns one request into an unbounded host
                        // loop — and this engine serves one request at a time, so that request *is*
                        // the server, with every other client queued behind it.
                        if g.mask_ms > MASK_BUDGET_MS {
                            return Err(Error::msg(format!(
                                "generate: grammar mask work reached {:.0} ms of host time after {} token(s) (last step allowed {} of the vocabulary) — this grammar's derivatives grow, so constraining it costs more than the decode it is meant to steer",
                                g.mask_ms,
                                gen.len(),
                                g.allowed
                            )));
                        }
                        self.stage_mask(&m)?;
                    }
                    self.stage_sampler(params, gen, gen.len() as u32, mask_on)?;
                    self.sync_sampler_inputs()?;
                }
                self.step(seq, id, pos)?;
                let picked = self.sampled()?;
                if let Some(g) = grammar.as_mut() {
                    // The mask was computed from the piece bytes, so the state advances by the same.
                    let piece = vocab
                        .expect("checked above")
                        .piece(picked)
                        .unwrap_or(&[])
                        .to_vec();
                    if !g.accept(&piece) {
                        return Err(Error::msg(format!(
                            "generate: token {picked} was sampled outside the grammar — the mask did not hold"
                        )));
                    }
                }
                if sampled {
                    // Free on this path: the sampler wrote it into pinned memory as it picked `picked`.
                    let (lp, pairs) = self.sampled_logprob()?;
                    logprobs.push(lp);
                    if params.n_probs > 0 {
                        top.push(pairs);
                    }
                }
                Ok(picked)
            })();
            match run {
                Ok(v) => {
                    next = v;
                    Some(v)
                }
                Err(e) => {
                    // `drive` has no way to report a failure, so the first one is kept and re-raised
                    // here rather than being turned into a completion that silently stopped early.
                    err.get_or_insert(e);
                    None
                }
            }
        };
        let mut dec = |gen: &[u32]| -> Vec<u8> {
            let bytes = decode(gen);
            if let Some(cb) = on_text.as_mut() {
                cb(&bytes);
            }
            bytes
        };
        let mut out = drive(prompt, max_tokens, stop, &mut dec, &mut step);
        out.logprobs = logprobs;
        out.top_logprobs = top;
        if let Some(g) = grammar {
            out.mask_ms = g.mask_ms;
            out.allowed_last = g.allowed;
        }
        match err {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scripted token source: `drive`'s stop behaviour has to be checked without a GPU, and the
    /// only honest way to check "a stop string split across two tokens truncates once" is to hand it
    /// the tokens and watch what comes out.
    #[allow(clippy::type_complexity)] // a scripted token source, spelled out once so each test stays a line
    fn scripted(
        tokens: &[&str],
    ) -> (
        impl Fn(&[u32]) -> Vec<u8>,
        impl FnMut(&[u32]) -> Option<u32>,
    ) {
        // Ids are the index into `tokens`; `decode` joins the pieces, which is all the loop needs to
        // see a byte-level stop arrive in parts.
        let ids: Vec<u32> = (0..tokens.len() as u32).collect();
        let owned: Vec<String> = tokens.iter().map(|s| s.to_string()).collect();
        let dec = move |gen: &[u32]| -> Vec<u8> {
            let mut s = String::new();
            for &g in gen {
                s.push_str(&owned[g as usize]);
            }
            s.into_bytes()
        };
        let mut it = ids.into_iter();
        let st = move |_: &[u32]| it.next();
        (dec, st)
    }

    fn stop(eos: &[u32], seqs: &[&str]) -> Stop {
        Stop::new(
            eos.to_vec(),
            &seqs.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        )
    }

    #[test]
    fn runs_to_the_token_budget_when_nothing_stops_it() {
        let (mut dec, mut st) = scripted(&["a", "b", "c", "d", "e"]);
        let out = drive(&[1, 2], 5, &stop(&[], &[]), &mut dec, &mut st);
        assert_eq!(out.reason, Reason::MaxTokens);
        assert_eq!(out.text, b"abcde".to_vec());
        assert_eq!(
            out.ids,
            vec![1, 2, 0, 1, 2, 3, 4],
            "the prompt is part of the transcript"
        );
    }

    #[test]
    fn an_eos_id_ends_the_turn_and_never_reaches_the_text() {
        // Id 2 is the end-of-turn token. It stops the loop before `decode` is asked about it, so a
        // token that detokenises to visible text still cannot leak.
        let (mut dec, mut st) = scripted(&["hi", " there", "<|im_end|>", "leak"]);
        let out = drive(&[], 10, &stop(&[2], &[]), &mut dec, &mut st);
        assert_eq!(out.reason, Reason::Eos);
        assert_eq!(out.text, b"hi there".to_vec());
        assert_eq!(
            out.ids,
            vec![0, 1, 2],
            "the end-of-turn id belongs to the transcript"
        );
    }

    #[test]
    fn a_stop_sequence_truncates_and_nothing_after_it_is_emitted() {
        let (mut dec, mut st) = scripted(&["Answer: 4", "2.", "\n\nUser: ", "more"]);
        let out = drive(&[], 10, &stop(&[], &["\nUser"]), &mut dec, &mut st);
        assert_eq!(out.reason, Reason::StopSequence);
        // The newline *before* the match is output: the stop sequence starts at the second one.
        assert_eq!(out.text, b"Answer: 42.\n".to_vec());
        assert_eq!(
            out.ids,
            vec![0, 1, 2],
            "the ids that produced the stop text are kept"
        );
    }

    #[test]
    fn a_stop_sequence_split_across_two_tokens_still_truncates() {
        // "\n\nUser" arrives as "\n" + "\nUser". A naive per-token scan misses it; the held-back tail
        // is what catches it, and the held-back bytes are released only when they turn out to be safe.
        let (mut dec, mut st) = scripted(&["ok", "\n", "\nUser: ", "x"]);
        let out = drive(&[], 10, &stop(&[], &["\n\nUser"]), &mut dec, &mut st);
        assert_eq!(out.reason, Reason::StopSequence);
        assert_eq!(out.text, b"ok".to_vec());
    }

    #[test]
    fn held_back_bytes_that_never_become_a_stop_sequence_are_released_at_the_end() {
        // "http" is a prefix of the stop string "https", so it has to be held back while generating —
        // it might still become one — and released by `finish` when the completion ends.
        let (mut dec, mut st) = scripted(&["see ht", "tp? more"]);
        let out = drive(&[], 2, &stop(&[], &["https"]), &mut dec, &mut st);
        assert_eq!(out.reason, Reason::MaxTokens);
        assert_eq!(out.text, b"see http? more".to_vec());
    }

    #[test]
    fn a_source_that_runs_dry_is_reported_separately_from_the_budget() {
        let (mut dec, mut st) = scripted(&["only"]);
        let out = drive(&[], 10, &stop(&[], &[]), &mut dec, &mut st);
        assert_eq!(out.reason, Reason::NoToken);
        assert_eq!(out.text, b"only".to_vec());
    }

    #[test]
    fn several_stop_sequences_and_the_earliest_one_wins() {
        let (mut dec, mut st) = scripted(&["a", "BEE", "c", "STOP", "d"]);
        let out = drive(&[], 10, &stop(&[], &["STOP", "BEE"]), &mut dec, &mut st);
        assert_eq!(out.reason, Reason::StopSequence);
        assert_eq!(out.text, b"a".to_vec());
    }
}
