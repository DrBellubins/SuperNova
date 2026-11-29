//! Stopping (design-plan §7 Phase 10.4 item 1): the rules that decide when a completion is over.
//!
//! Two independent mechanisms, and the reason they live in `sn-core` rather than in `sn run` and in
//! `sn serve` separately is the Phase 10 failure mode named in the plan — *a text decision made
//! twice*. A served token and a token printed by `sn run` must stop in the same place.
//!
//! 1. **EOS** (`eos` below, for this checkpoint `<|im_end|>` 248046) is a *token id* test. The
//!    sampled id is already in pinned host memory (`sn_hip::decode::PIN_SAMPLE`), so this costs a
//!    host comparison on a value the loop has already read: no launch, no copy, P1 untouched.
//!    [`Stop::eos`] is the whole mechanism, and a request can add more ids to it (`stop` entries
//!    that are special pieces resolve to ids — see [`sn_core::chat::stop_ids`]).
//!
//! 2. **Stop sequences** are a *text* test, run on the detokenised buffer, because a stop string
//!    does not respect token boundaries: the model may emit `"``" `" `"python"` where the stop is
//!    `` "```" ``, or split `` "\n\nUser:" `` across three tokens. Three rules follow, and they are
//!    the rules [`Stream`] implements:
//!
//!    * the match is searched in the whole accumulated buffer, so a match that only became visible
//!      after detokenising a second token is still found;
//!    * the stop text itself is **never** in the output — the buffer is truncated at the match;
//!    * while streaming, any trailing bytes that could still grow into a stop sequence are **held
//!      back** and not sent ([`held_back`]), then released on [`Stream::finish`] once nothing can
//!      match them any more. Without the hold-back a client sees half a stop string.
//!
//! Nothing here is async, allocation-heavy or Unicode-aware: matching is on bytes, exactly as the
//! reference server matches them (`common/part.cpp`'s `split` runs on the decoded string's bytes).

/// The stop rules of one request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stop {
    /// Token ids that end the turn. For this checkpoint: `<|im_end|>` 248046 (also
    /// `tokenizer.ggml.eos_token_id`). Empty = never stop on a token.
    pub eos: Vec<u32>,
    /// Byte sequences matched on the decoded buffer, in the order the caller listed them.
    pub sequences: Vec<Vec<u8>>,
}

impl Stop {
    /// Sequences are filtered for empties (an empty stop would truncate every completion to "") and
    /// de-duplicated, keeping the first occurrence.
    pub fn new(eos: Vec<u32>, sequences: &[String]) -> Stop {
        let mut seq: Vec<Vec<u8>> = Vec::new();
        for s in sequences {
            let b = s.as_bytes().to_vec();
            if b.is_empty() || seq.contains(&b) {
                continue;
            }
            seq.push(b);
        }
        Stop { eos, sequences: seq }
    }

    /// True when nothing can stop a request but its token budget — the path `sn run` has always
    /// taken, and the path that pays nothing for this module.
    pub fn none(&self) -> bool {
        self.eos.is_empty() && self.sequences.is_empty()
    }

    /// Rule 1: does this sampled id end the turn.
    pub fn eos(&self, id: u32) -> bool {
        self.eos.contains(&id)
    }
}

/// The earliest occurrence of `needle` in `haystack`. Bytes, not chars: the reference matches the
/// decoded bytes too, and a stop string that splits a multi-byte character still truncates there.
pub fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// The first stop match in `buf`, as `(index, length)` — the earliest start over all sequences, and
/// at one start the longest sequence that matches there (so `["ab", "abc"]` reports the 3-byte one
/// and `["abc","ab"]` does not change the answer).
pub fn first_match(buf: &[u8], sequences: &[Vec<u8>]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for s in sequences {
        if let Some(i) = find(buf, s) {
            match best {
                Some((bi, bl)) if bi < i || (bi == i && bl >= s.len()) => {}
                _ => best = Some((i, s.len())),
            }
        }
    }
    best
}

/// How many trailing bytes of `buf` must not be sent yet: the longest suffix of `buf` that is a
/// *proper* prefix of some stop sequence. A full match is not a prefix, so `held_back` never holds
/// back text that has already matched — [`first_match`] reports that instead.
///
/// `held_back("Re", ["```"])` is 0, `held_back("Re`", ["```"])` is 1, `held_back("Re``", ["```"])`
/// is 2, and `held_back("Re```", ["```"])` is 0 (because it is a match, not a prefix).
pub fn held_back(buf: &[u8], sequences: &[Vec<u8>]) -> usize {
    if first_match(buf, sequences).is_some() {
        return 0;
    }
    let mut max = 0usize;
    for s in sequences {
        // A full match is a match, not a held-back prefix.
        let take = s.len() - 1;
        for k in (1..=take.min(buf.len())).rev() {
            if buf[buf.len() - k..] == s[..k] {
                if k > max {
                    max = k;
                }
                break;
            }
        }
    }
    max
}

/// Why a stream ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// Still generating.
    Running,
    /// A stop sequence was found; the text ends before it.
    StopSequence,
    /// The buffer ran out and nothing matched; [`Stream::finish`] releases what was held back.
    Budget,
}

/// The streaming state machine over the detokenised buffer.
///
/// Feed every newly detokenised byte with [`Stream::push`], send what [`Stream::drain`] hands back,
/// and end with [`Stream::finish`]. Once a stop sequence has matched, the stream is closed: no
/// further push produces any text, which is what keeps a speculative rollback or an over-eager
/// detokenizer from leaking text past the stop.
#[derive(Clone, Debug)]
pub struct Stream {
    sequences: Vec<Vec<u8>>,
    buf: Vec<u8>,
    /// Bytes already handed to the caller.
    sent: usize,
    /// Index into `buf` of the stop match, once there is one.
    matched: Option<usize>,
}

impl Stream {
    pub fn new(sequences: &[Vec<u8>]) -> Stream {
        Stream { sequences: sequences.to_vec(), buf: Vec::new(), sent: 0, matched: None }
    }

    pub fn push(&mut self, bytes: &[u8]) {
        if self.matched.is_some() {
            return;
        }
        self.buf.extend_from_slice(bytes);
    }

    /// The bytes safe to send now, advancing past them. Empty while the tail is a possible stop
    /// prefix ([`held_back`]).
    pub fn drain(&mut self) -> Vec<u8> {
        if let Some(at) = self.matched {
            let out = self.buf[self.sent..at].to_vec();
            self.sent = at;
            return out;
        }
        if let Some((at, _)) = first_match(&self.buf, &self.sequences) {
            self.matched = Some(at);
            let out = self.buf[self.sent..at].to_vec();
            self.sent = at;
            return out;
        }
        let keep = held_back(&self.buf, &self.sequences);
        // `max(sent)`: after `finish` everything has been released, and a later `drain` (or `text`)
        // must be a no-op rather than a `sent > until` slice.
        let until = (self.buf.len() - keep).max(self.sent);
        let out = self.buf[self.sent..until].to_vec();
        self.sent = until;
        out
    }

    /// The end of the stream: releases anything still held back (it can no longer become a stop
    /// sequence, because generation is over) and says why the stream ended.
    pub fn finish(&mut self) -> (Vec<u8>, End) {
        if self.matched.is_some() {
            return (Vec::new(), End::StopSequence);
        }
        let out = self.buf[self.sent..].to_vec();
        self.sent = self.buf.len();
        (out, End::Budget)
    }

    /// Everything the stream produced, stop text removed. The non-streaming path: push every token,
    /// then call this.
    pub fn text(&mut self) -> Vec<u8> {
        while !self.drain().is_empty() {}
        self.finish();
        self.buf[..self.sent].to_vec()
    }

    /// True once the stop sequence is in the buffer — the caller stops generating on it.
    pub fn stopped(&self) -> bool {
        self.matched.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seqs(v: &[&str]) -> Vec<Vec<u8>> {
        v.iter().map(|s| s.as_bytes().to_vec()).collect()
    }

    #[test]
    fn eos_is_a_token_id_test_and_nothing_more() {
        let s = Stop::new(vec![248046], &[]);
        assert!(s.eos(248046));
        assert!(!s.eos(0));
        assert!(s.sequences.is_empty());
        // Empty and duplicate stop strings are not stop rules.
        let s = Stop::new(vec![], &["x".into(), "".into(), "x".into()]);
        assert_eq!(s.sequences.len(), 1);
        assert!(!s.none());
        assert!(Stop::default().none());
    }


    #[test]
    fn a_stop_sequence_may_span_the_boundary_between_two_tokens() {
        // The stop is "\n\nUser:" and the model emits it as "\n\nU" then "ser:".
        let mut st = Stream::new(&seqs(&["\n\nUser:"]));
        st.push(b"Hi\n\nU");
        assert_eq!(st.drain(), b"Hi".to_vec(), "the trailing U could still become the stop");
        assert!(!st.stopped());
        st.push(b"ser: more");
        assert_eq!(st.drain(), b"".to_vec());
        assert!(st.stopped());
        let (rest, end) = st.finish();
        assert_eq!(rest, b"");
        assert_eq!(end, End::StopSequence);
        assert_eq!(st.text(), b"Hi");
    }

    #[test]
    fn held_back_never_leaks_a_partial_stop_and_finish_releases_it() {
        let mut st = Stream::new(&seqs(&["```"]));
        st.push(b"code `");
        assert_eq!(st.drain(), b"code ".to_vec(), "only the backtick is ambiguous, the space is not");
        st.push(b"`");
        assert_eq!(st.drain(), b"", "two backticks are a proper prefix of the stop");
        // Generation ends before the third backtick: the held-back bytes are real text after all.
        let (rest, end) = st.finish();
        assert_eq!(rest, b"``");
        assert_eq!(end, End::Budget);
        assert_eq!(st.text(), b"code ``");
    }

    #[test]
    fn the_stop_text_itself_is_never_in_the_output() {
        let mut st = Stream::new(&seqs(&["END"]));
        st.push(b"bodyENDbody");
        assert_eq!(st.text(), b"body");
        // A stop at the very start truncates everything.
        let mut st = Stream::new(&seqs(&["END"]));
        st.push(b"ENDbody");
        assert_eq!(st.text(), b"");
        assert!(st.stopped());
    }

    #[test]
    fn the_earliest_match_wins_and_at_one_start_the_longest_sequence() {
        let s = seqs(&["ab", "abc", "z"]);
        assert_eq!(first_match(b"xxabcz", &s), Some((2, 3)));
        assert_eq!(first_match(b"zabc", &s), Some((0, 1)));
        assert_eq!(first_match(b"nothing", &s), None);
        // The order the caller listed them in does not change the answer.
        let r = seqs(&["abc", "ab"]);
        assert_eq!(first_match(b"xxab", &r), Some((2, 2)));
    }

    #[test]
    fn matching_is_on_bytes_so_a_stop_may_split_a_multibyte_character() {
        // "é" is 0xC3 0xA9; a stop starting at 0xA9 truncates inside the character, as the
        // reference's byte-level split does.
        let mut st = Stream::new(&[vec![0xA9u8]]);
        st.push("aé".as_bytes());
        assert_eq!(st.text(), b"a\xc3");
    }

    #[test]
    fn held_back_only_holds_back_one_suffix_at_a_time() {
        // Only the *trailing* suffix is ambiguous; text before it is already safe.
        assert_eq!(held_back(b"a`b`", &seqs(&["```"])), 1);
        assert_eq!(held_back(b"a`b", &seqs(&["```"])), 0);
        assert_eq!(held_back(b"", &seqs(&["```"])), 0);
        assert_eq!(held_back(b"```", &seqs(&["```"])), 0);
    }
}
