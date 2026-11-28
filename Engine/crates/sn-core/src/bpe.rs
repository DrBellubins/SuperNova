//! BPE: the Qwen3.5 pre-tokenizer, the merge loop, and reading ids back as bytes.
//!
//! The pipeline, end to end, is the one the reference implements for a `gpt2`-model GGUF with
//! `pre = "qwen35"`, and every step below is stated where it is used:
//!
//! ```text
//! text ──specials──▶ fragments (text | special id)          split_specials
//! text ──qwen35──▶ words (codepoint runs)                  qwen35_offsets
//! words ──byte space──▶ merge alphabet                      text::to_byte_space
//!       ──merge ranks──▶ symbols ──vocab──▶ ids             merge_word
//! ids ──piece_bytes──▶ bytes                                decode
//! ```
//!
//! Two deliberate omissions, both measured against `Tools/tok` rather than assumed:
//! no normalisation step (`e` + U+0301 does **not** merge into the precomposed id on this file),
//! and no space trimming (`clean_spaces = 0`).

use std::collections::HashMap;

use crate::gguf::Gguf;
use crate::text::{self, CLS_LETTER, CLS_MARK, CLS_NUMBER, CLS_WHITESPACE};
use crate::vocab::{Kind, Vocab};
use crate::{Error, Result};

/// Separates the two halves of a merge key. No UTF-8 sequence contains 0xFF, and every symbol is
/// a slice of valid UTF-8, so this byte can never appear inside either half.
const MERGE_SEP: u8 = 0xFF;

/// A word split out of the input, still in byte space (the merge alphabet).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word(pub Vec<u8>);

pub struct Tokenizer {
    pub vocab: Vocab,
    /// `"left" + MERGE_SEP + "right"` -> rank. Ranks are the file's merge order; the first merge
    /// of a duplicated pair keeps its rank, as the reference's map does.
    merges: HashMap<Vec<u8>, u32>,
}

impl Tokenizer {
    pub fn load(gg: &Gguf) -> Result<Tokenizer> {
        let vocab = Vocab::load(gg)?;
        if vocab.pre != "qwen35" {
            return Err(Error::msg(format!(
                "tokenizer.ggml.pre = {:?}: this engine implements the qwen35 pre-tokenizer only",
                vocab.pre
            )));
        }
        let merges = gg.arr_str("tokenizer.ggml.merges")?;
        let mut map = HashMap::with_capacity(merges.len() * 2);
        for (rank, merge) in merges.iter().enumerate() {
            // Split at the FIRST space: the reference does (`strchr(word + 1, ' ')`), and it has
            // to, because a piece may itself contain a space.
            let bytes = merge.as_bytes();
            let Some(sep) = bytes[1..].iter().position(|&b| b == b' ').map(|p| p + 1) else {
                continue;
            };
            let mut key = Vec::with_capacity(bytes.len() + 1);
            key.extend_from_slice(&bytes[..sep]);
            key.push(MERGE_SEP);
            key.extend_from_slice(&bytes[sep + 1..]);
            map.entry(key).or_insert(rank as u32);
        }
        Ok(Tokenizer { vocab, merges: map })
    }

    /// How many merge rules were read. Diagnostics and the Phase 10.1 checks.
    pub fn n_merges(&self) -> usize {
        self.merges.len()
    }

    fn rank(&self, left: &[u8], right: &[u8]) -> Option<u32> {
        let mut key = Vec::with_capacity(left.len() + right.len() + 1);
        key.extend_from_slice(left);
        key.push(MERGE_SEP);
        key.extend_from_slice(right);
        self.merges.get(&key).copied()
    }

    // -----------------------------------------------------------------------------------------
    // encode
    // -----------------------------------------------------------------------------------------

    /// Turn text into ids.
    ///
    /// * `parse_special` — match the vocabulary's special pieces (`<|im_end|>`, `<tool_call>`, …)
    ///   as single tokens. `/tokenize`'s flag of the same name; always true for a rendered prompt.
    /// * `add_special` — honour `add_bos_token` / `add_eos_token`. Both are false here, so today
    ///   this adds nothing; it exists because the flag is part of the served contract.
    pub fn encode(&self, text_in: &[u8], parse_special: bool, add_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_special && self.vocab.add_bos && self.vocab.bos >= 0 {
            out.push(self.vocab.bos as u32);
        }
        for frag in self.split_specials(text_in, parse_special) {
            match frag {
                Fragment::Special(id) => out.push(id),
                Fragment::Text(range) => {
                    for word in self.pre_split(&text_in[range]) {
                        self.merge_word(&word.0, &mut out);
                    }
                }
            }
        }
        if add_special && self.vocab.add_eos && self.vocab.eos >= 0 {
            out.push(self.vocab.eos as u32);
        }
        out
    }

    /// Split on special pieces, longest match first. Returns text ranges (in bytes of `text_in`)
    /// and special ids, in order.
    fn split_specials(&self, text_in: &[u8], parse_special: bool) -> Vec<Fragment> {
        if self.vocab.specials().is_empty() {
            return vec![Fragment::Text(0..text_in.len())];
        }
        let mut out = Vec::new();
        let mut i = 0usize;
        let mut start = 0usize;
        while i < text_in.len() {
            let mut hit: Option<(&[u8], u32)> = None;
            for (piece, id) in self.vocab.specials() {
                // parse_special = false asks for the reference's rule: CONTROL and UNKNOWN pieces
                // stay ordinary text, USER_DEFINED pieces are still split out (that is what lets a
                // client tokenise a prompt that contains <|im_start|> without the markers becoming
                // punctuation).
                if !parse_special && self.vocab.kind(*id) != Some(Kind::UserDefined) {
                    continue;
                }
                if text_in[i..].starts_with(piece) {
                    // specials are kept longest-first, so the first hit is the longest
                    hit = Some((piece.as_slice(), *id));
                    break;
                }
            }
            match hit {
                Some((piece, id)) => {
                    if start < i {
                        out.push(Fragment::Text(start..i));
                    }
                    out.push(Fragment::Special(id));
                    i += piece.len();
                    start = i;
                }
                None => i += text::utf8_len(text_in[i]).max(1),
            }
        }
        if start < text_in.len() {
            out.push(Fragment::Text(start..text_in.len()));
        }
        out
    }

    /// The pre-tokenizer: words of the input, in byte space. Exposed for the differential test and
    /// for `sn tokenize --words`.
    pub fn pre_split(&self, text_in: &[u8]) -> Vec<Word> {
        match self.vocab.pre.as_str() {
            "qwen35" => {
                let cpts = text::to_chars(text_in);
                let mut out = Vec::new();
                let mut pos = 0usize;
                for n in qwen35_offsets(&cpts) {
                    let mut word = String::new();
                    for &c in &cpts[pos..pos + n] {
                        word.push(c);
                    }
                    pos += n;
                    out.push(Word(text::to_byte_space(word.as_bytes())));
                }
                out
            }
            other => {
                unreachable!("pre = {other} is rejected by Tokenizer::load")
            }
        }
    }

    /// The merge loop for one byte-space word: merge the lowest-ranked pair until none applies,
    /// then look every symbol up in the vocabulary. Unmatched symbols fall back to their individual
    /// bytes, as the reference's fallback does, and are counted in `self.fallback` diagnostics by
    /// the caller that asks ([`Tokenizer::encode_with_fallback`]).
    fn merge_word(&self, word: &[u8], out: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        // Symbols start as the characters of the word, which is exactly the bytes it stands for.
        let mut syms: Vec<(usize, usize)> = Vec::new();
        let mut off = 0usize;
        while off < word.len() {
            let n = text::utf8_len(word[off]);
            syms.push((off, n));
            off += n;
        }

        while syms.len() >= 2 {
            // The lowest-ranked mergeable adjacent pair.
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len() - 1 {
                let (a, al) = syms[i];
                let (b, bl) = syms[i + 1];
                if let Some(rank) = self.rank(&word[a..a + al], &word[b..b + bl]) {
                    if best.map(|(r, _)| rank < r).unwrap_or(true) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            // Merge this pair everywhere it occurs, left to right and non-overlapping: the same
            // fixed point the reference's priority queue reaches.
            let (la, ll) = syms[i];
            let (lb, rl) = syms[i + 1];
            let (left, right) = (word[la..la + ll].to_vec(), word[lb..lb + rl].to_vec());
            let mut k = 0usize;
            while k + 1 < syms.len() {
                let (oa, ol) = syms[k];
                let (ob, or) = syms[k + 1];
                if word[oa..oa + ol] == left[..] && word[ob..ob + or] == right[..] {
                    syms[k] = (oa, ol + or);
                    syms.remove(k + 1);
                    k += 1;
                } else {
                    k += 1;
                }
            }
        }

        for (off, len) in syms {
            let sym = &word[off..off + len];
            match self.vocab.token_id(sym) {
                Some(id) => out.push(id),
                None => {
                    // Byte fallback, literally as the reference writes it: look up each single raw
                    // byte of the symbol and drop the ones the vocabulary has no token for.
                    for j in 0..sym.len() {
                        if let Some(id) = self.vocab.token_id(&sym[j..j + 1]) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------------------------
    // decode
    // -----------------------------------------------------------------------------------------

    /// Ids back to bytes: total, because every id has a piece ([`Vocab::piece_bytes`]).
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(&self.vocab.piece_bytes(id));
        }
        out
    }
}

enum Fragment {
    Text(std::ops::Range<usize>),
    Special(u32),
}

// ---------------------------------------------------------------------------------------------
// the Qwen3.5 pre-tokenizer
// ---------------------------------------------------------------------------------------------
//
// The pattern, as the reference states it:
//
// ```text
// (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   | \p{N}
//   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   | \s*[\r\n]+
//   | \s+(?!\S)
//   | \s+
// ```
//
// Matching it left to right over codepoints, in that order, is what `qwen35_offsets` does as a
// state machine: each branch has a test that says "this branch matches here" and a consumer that
// says how far it reaches. `offsets` are word *lengths in codepoints*, and the whole input is one
// group (the reference only groups for regexes it evaluates with a real regex engine).

/// `unicode_tolower` is a codepoint -> codepoint map, so a character whose lowercase form is more
/// than one character does not lowercase at all for this test.
fn lower_one(c: char) -> char {
    let mut l = c.to_lowercase();
    let first = l.next().unwrap_or(c);
    if l.next().is_some() {
        c
    } else {
        first
    }
}

fn qwen35_offsets(cpts: &[char]) -> Vec<usize> {
    let end = cpts.len();
    let linebreak = |pos: usize| matches!(cpts.get(pos), Some('\r') | Some('\n'));
    // cls() of a codepoint, or 0 past the end.
    let cls_at = |pos: usize| -> u8 {
        if pos < end {
            text::cls(cpts[pos] as u32)
        } else {
            0
        }
    };
    let letter = |pos: usize| cls_at(pos) & CLS_LETTER != 0;
    let mark = |pos: usize| cls_at(pos) & CLS_MARK != 0;
    let number = |pos: usize| cls_at(pos) & CLS_NUMBER != 0;
    let space = |pos: usize| cls_at(pos) & CLS_WHITESPACE != 0;
    // The reference's `flags.as_uint()` is nonzero for any real codepoint (every codepoint has a
    // category bit, unassigned ones included), so for this pattern it means "still inside".
    let defined = |pos: usize| pos < end;

    let mut out: Vec<usize> = Vec::new();
    let mut prev_end = 0usize;
    let add = |end_pos: usize, out: &mut Vec<usize>, prev_end: &mut usize| {
        debug_assert!(end_pos >= *prev_end);
        if end_pos > *prev_end {
            out.push(end_pos - *prev_end);
        }
        *prev_end = end_pos;
    };

    let mut pos = 0usize;
    while pos < end {
        let c = cpts[pos]; // in range by the loop condition

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && pos + 1 < end {
            let n1 = lower_one(cpts[pos + 1]);
            if matches!(n1, 's' | 't' | 'm' | 'd') {
                pos += 2;
                add(pos, &mut out, &mut prev_end);
                continue;
            }
            if pos + 2 < end {
                let n2 = lower_one(cpts[pos + 2]);
                if matches!((n1, n2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    pos += 3;
                    add(pos, &mut out, &mut prev_end);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(c == '\r' || c == '\n' || number(pos))
            && (letter(pos) || mark(pos) || mark(pos + 1) || letter(pos + 1))
        {
            pos += 1;
            while letter(pos) || mark(pos) {
                pos += 1;
            }
            add(pos, &mut out, &mut prev_end);
            continue;
        }

        // \p{N}
        if number(pos) {
            pos += 1;
            add(pos, &mut out, &mut prev_end);
            continue;
        }

        //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let next_of_c = if c == ' ' { pos + 1 } else { pos };
        if !(space(next_of_c) || letter(next_of_c) || mark(next_of_c) || number(next_of_c))
            && defined(pos)
        {
            if c == ' ' {
                pos += 1;
            }
            while !(space(pos) || letter(pos) || mark(pos) || number(pos)) && defined(pos) {
                pos += 1;
            }
            while linebreak(pos) {
                pos += 1;
            }
            add(pos, &mut out, &mut prev_end);
            continue;
        }

        // \s*[\r\n]+ | \s+(?!\S) | \s+
        let mut ws = 0usize;
        let mut after_last_linebreak = 0usize;
        while space(pos + ws) {
            if linebreak(pos + ws) {
                after_last_linebreak = pos + ws + 1;
            }
            ws += 1;
        }
        if after_last_linebreak > 0 {
            pos = after_last_linebreak;
            add(pos, &mut out, &mut prev_end);
            continue;
        }
        if ws > 1 && defined(pos + ws) {
            pos += ws - 1;
            add(pos, &mut out, &mut prev_end);
            continue;
        }
        if ws > 0 {
            pos += ws;
            add(pos, &mut out, &mut prev_end);
            continue;
        }

        // no branch matched: one codepoint on its own
        pos += 1;
        add(pos, &mut out, &mut prev_end);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text_s: &str) -> Vec<String> {
        let cpts = text::to_chars(text_s.as_bytes());
        let mut out = Vec::new();
        let mut pos = 0;
        for n in qwen35_offsets(&cpts) {
            out.push(cpts[pos..pos + n].iter().collect::<String>());
            pos += n;
        }
        out
    }

    #[test]
    fn contractions_come_out_on_their_own() {
        // A word boundary falls before the contraction, and the optional non-letter prefix of the
        // letter branch is what attaches a leading space to the next word.
        assert_eq!(words("don't stop"), ["don", "'t", " stop"]);
        assert_eq!(words("I'll've"), ["I", "'ll", "'ve"]);
        assert_eq!(words("'S"), ["'S"]); // (?i) applies to the letters, not to the quote
    }

    #[test]
    fn letter_runs_are_greedy_and_take_their_marks() {
        // [\p{L}\p{M}]+ is greedy: marks and the letters after them stay in one word. What
        // distinguishes this pattern from Qwen2's is that marks are in the run at all.
        assert_eq!(words("e\u{301}x"), ["e\u{301}x"]);
        assert_eq!(words("\u{0301}x"), ["\u{0301}x"]); // a bare mark starts a run too
        assert_eq!(words("a b"), ["a", " b"]);
    }

    #[test]
    fn digits_split_one_by_one() {
        assert_eq!(words("3.14"), ["3", ".", "1", "4"]);
        assert_eq!(words("-3.14"), ["-", "3", ".", "1", "4"]);
        assert_eq!(words("a100"), ["a", "1", "0", "0"]);
    }

    #[test]
    fn whitespace_follows_the_three_whitespace_branches() {
        assert_eq!(words("a  \n b"), ["a", "  \n", " b"]); // \s*[\r\n]+, then the letter branch
        assert_eq!(words("a  b"), ["a", " ", " b"]); // \s+(?!\S) leaves the last space to the next word
        assert_eq!(words("a\t\t\t"), ["a", "\t\t\t"]); // \s+ at the end of the group
        assert_eq!(words("a \t b"), ["a", " \t", " b"]); // \s+(?!\S) stops before the last space
    }

    #[test]
    fn punctuation_runs_swallow_their_trailing_newlines() {
        // " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*" takes the whole punctuation run as one word.
        assert_eq!(words("(**)\n"), ["(**)\n"]);
        assert_eq!(words("a\r\nb"), ["a", "\r\n", "b"]);
    }
}