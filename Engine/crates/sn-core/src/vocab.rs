//! The checkpoint's vocabulary: id ↔ piece, token kinds, the specials table, and the tokenizer
//! metadata that decides how text is turned into ids.
//!
//! Everything here is read out of the GGUF (`tokenizer.ggml.*`); nothing is assumed from another
//! model. What the file says about this checkpoint, and what this module therefore does:
//!
//! | key | value | used for |
//! |---|---|---|
//! | `tokenizer.ggml.model` | `gpt2` | the BPE merge loop ([`crate::bpe`]) |
//! | `tokenizer.ggml.pre` | `qwen35` | which pre-tokenizer pattern splits words |
//! | `tokenizer.ggml.tokens` | 248 320 pieces | piece ↔ id |
//! | `tokenizer.ggml.merges` | 247 587 pairs | merge ranks, in file order |
//! | `tokenizer.ggml.token_type` | CONTROL / USER_DEFINED / BYTE / NORMAL | what may match as a special, and how a piece becomes bytes |
//! | `tokenizer.ggml.eos_token_id` / `padding_token_id` | 248046 / 248044 | stop ids |
//! | `tokenizer.ggml.add_bos_token` / `add_eos_token` | false / false | `add_special` adds nothing |
//! | `tokenizer.ggml.normalizer.nfc` | true | recorded, **not applied** — see [`Vocab::nfc`] |
//!
//! Pieces are stored exactly as the file stores them, i.e. already in GPT-2 **byte space**
//! ([`crate::text::to_byte_space`]). [`Vocab::piece_bytes`] is the one place that leaves byte
//! space, and it is what makes detokenisation total: any id yields bytes.

use std::collections::HashMap;

use crate::gguf::Gguf;
use crate::text;
use crate::{Error, Result};

/// `tokenizer.ggml.token_type` values.
pub mod token_type {
    pub const UNKNOWN: u32 = 0;
    pub const NORMAL: u32 = 1;
    pub const UNUSED: u32 = 2;
    pub const CONTROL: u32 = 3;
    pub const USER_DEFINED: u32 = 4;
    pub const BYTE: u32 = 5;
    pub const UNDEFINED: u32 = 6;
}

/// What a piece is, decoded from `token_type`. This decides two things only: whether the piece may
/// match as a special token, and whether reading it back produces its literal text, its byte-space
/// decoding, or a single raw byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Unknown,
    Normal,
    Unused,
    Control,
    UserDefined,
    Byte,
    Undefined,
}

impl Kind {
    fn from_type(t: u32) -> Kind {
        match t {
            token_type::UNKNOWN => Kind::Unknown,
            token_type::UNUSED => Kind::Unused,
            token_type::CONTROL => Kind::Control,
            token_type::USER_DEFINED => Kind::UserDefined,
            token_type::BYTE => Kind::Byte,
            token_type::UNDEFINED => Kind::Undefined,
            _ => Kind::Normal,
        }
    }

    /// Matched as a whole token when `parse_special` is set: CONTROL, USER_DEFINED and UNKNOWN.
    /// This is the same set the reference builds its special-token cache from.
    pub fn is_special(&self) -> bool {
        matches!(self, Kind::Control | Kind::UserDefined | Kind::Unknown)
    }
}

/// The vocabulary half of a tokenizer. Cheap to keep next to an open model: the pieces are copied
/// out of the GGUF once, and the id / merge maps are built once.
pub struct Vocab {
    pieces: Vec<Vec<u8>>,
    kinds: Vec<Kind>,
    /// piece bytes -> id. The last id wins for a duplicate piece, as the reference's map does.
    ids: HashMap<Vec<u8>, u32>,
    /// The special pieces, longest first, so a longest match wins at any position.
    specials: Vec<(Vec<u8>, u32)>,
    pub n_vocab: u32,
    pub eos: i64,
    pub pad: i64,
    pub bos: i64,
    pub unk: u32,
    pub add_bos: bool,
    pub add_eos: bool,
    /// `tokenizer.ggml.pre`, kept as the string the file has it in (`"qwen35"`).
    pub pre: String,
    pub model: String,
    /// `tokenizer.ggml.normalizer.nfc`. **Recorded but not applied**: this checkpoint's BPE path
    /// does not normalise (measured against `Tools/tok` 2026-11-28: `e` + U+0301 encodes as two
    /// ids, not the one id of the precomposed form), so applying NFC here would break the
    /// id-identical gate. The flag is kept because a future file may set it for a path that does.
    pub nfc: bool,
    /// `tokenizer.ggml.clean_spaces`, which the reference ignores for a byte-space BPE.
    pub clean_spaces: bool,
    /// `tokenizer.ggml.byte_fallback`; absent here, because byte fallback is implied by the BYTE
    /// tokens and by the "no merge applies" path in the BPE loop.
    pub byte_fallback: bool,
    /// First id whose kind is BYTE, when the BYTE ids form one contiguous run — the only way a
    /// `[PAD248077]`-style name can be read back as a byte (see [`Vocab::piece_bytes`]).
    byte_first: Option<u32>,
    byte_last: Option<u32>,
}

impl Vocab {
    /// Read the vocabulary out of an open GGUF.
    pub fn load(gg: &Gguf) -> Result<Vocab> {
        let model = gg.str("tokenizer.ggml.model")?.to_string();
        if model != "gpt2" {
            return Err(Error::msg(format!(
                "tokenizer.ggml.model = {model:?}: only the gpt2 BPE is implemented"
            )));
        }
        let pre = gg.str("tokenizer.ggml.pre")?.to_string();
        let tokens = gg.arr_str("tokenizer.ggml.tokens")?;
        let types = gg
            .opt_arr_u32("tokenizer.ggml.token_type")
            .unwrap_or_else(|| vec![token_type::NORMAL; tokens.len()]);
        if types.len() != tokens.len() {
            return Err(Error::msg(format!(
                "tokenizer.ggml.token_type has {} entries for {} tokens",
                types.len(),
                tokens.len()
            )));
        }

        let n_vocab = tokens.len() as u32;
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut kinds = Vec::with_capacity(tokens.len());
        let mut ids = HashMap::with_capacity(tokens.len() * 2);
        for (i, piece) in tokens.iter().enumerate() {
            let bytes = piece.as_bytes().to_vec();
            ids.insert(bytes.clone(), i as u32);
            pieces.push(bytes);
            kinds.push(Kind::from_type(types[i]));
        }

        // Longest first: the reference sorts its special-token cache by piece length for exactly
        // this reason, and it matters the moment one special is a prefix of another.
        let mut specials: Vec<(Vec<u8>, u32)> = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| k.is_special())
            .map(|(i, _)| (pieces[i].clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let byte_ids: Vec<u32> = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| **k == Kind::Byte)
            .map(|(i, _)| i as u32)
            .collect();
        let (byte_first, byte_last) = if byte_ids.is_empty() {
            (None, None)
        } else {
            let lo = *byte_ids.iter().min().unwrap();
            let hi = *byte_ids.iter().max().unwrap();
            if hi - lo + 1 == byte_ids.len() as u32 {
                (Some(lo), Some(hi))
            } else {
                (None, None)
            }
        };

        let id_of = |key: &str| gg.opt_u32(key).map(|v| v as i64).unwrap_or(-1);
        Ok(Vocab {
            pieces,
            kinds,
            ids,
            specials,
            n_vocab,
            eos: id_of("tokenizer.ggml.eos_token_id"),
            pad: id_of("tokenizer.ggml.padding_token_id"),
            bos: id_of("tokenizer.ggml.bos_token_id"),
            unk: gg.opt_u32("tokenizer.ggml.unknown_token_id").unwrap_or(0),
            add_bos: gg.opt_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
            add_eos: gg.opt_bool("tokenizer.ggml.add_eos_token").unwrap_or(false),
            pre,
            model,
            nfc: gg.opt_bool("tokenizer.ggml.normalizer.nfc").unwrap_or(false),
            clean_spaces: gg.opt_bool("tokenizer.ggml.clean_spaces").unwrap_or(false),
            byte_fallback: gg.opt_bool("tokenizer.ggml.byte_fallback").unwrap_or(false),
            byte_first,
            byte_last,
        })
    }

    pub fn n_tokens(&self) -> usize {
        self.pieces.len()
    }

    pub fn kind(&self, id: u32) -> Option<Kind> {
        self.kinds.get(id as usize).copied()
    }

    /// The piece as the file stores it — byte space included. This is the string a merge or a
    /// vocabulary lookup is matched against.
    pub fn piece(&self, id: u32) -> Option<&[u8]> {
        self.pieces.get(id as usize).map(|p| p.as_slice())
    }

    pub fn token_id(&self, piece: &[u8]) -> Option<u32> {
        self.ids.get(piece).copied()
    }

    /// The specials, longest piece first.
    pub fn specials(&self) -> &[(Vec<u8>, u32)] {
        &self.specials
    }

    /// The id of a special by its exact text, e.g. `<|im_end|>`.
    pub fn special_id(&self, text_s: &str) -> Option<u32> {
        let id = self.token_id(text_s.as_bytes())?;
        self.kind(id).filter(|k| k.is_special())?;
        Some(id)
    }

    /// Every id a reply must stop on: EOS, and the pad id when the file names one.
    pub fn stop_ids(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for id in [self.eos, self.pad] {
            if id >= 0 && (id as u32) < self.n_vocab && !out.contains(&(id as u32)) {
                out.push(id as u32);
            }
        }
        out
    }

    /// The bytes a token stands for. CONTROL / USER_DEFINED / UNKNOWN pieces are literal text,
    /// NORMAL pieces are read out of byte space, and BYTE pieces are the single raw byte their id
    /// position stands for — the file names them `[PAD248077]`…, so their position in the
    /// contiguous run is the only byte they can mean. (The reference parses those names as hex and
    /// gets the same byte for all of them; matching that would reproduce a bug, so this does not.)
    pub fn piece_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.piece(id) else {
            return Vec::new();
        };
        match self.kind(id) {
            Some(Kind::Normal) => text::from_byte_space(piece),
            Some(Kind::Byte) => match (self.byte_first, self.byte_last) {
                (Some(lo), Some(hi)) if id >= lo && id <= hi => vec![(id - lo) as u8],
                _ => piece.to_vec(),
            },
            _ => piece.to_vec(),
        }
    }

    /// A short description for logs and `/props`.
    pub fn describe(&self) -> String {
        format!(
            "vocab {} tokens, model={}, pre={}, specials={}, eos={}, pad={}, bos={}, add_bos={}, add_eos={}, nfc={}",
            self.n_vocab,
            self.model,
            self.pre,
            self.specials.len(),
            self.eos,
            self.pad,
            self.bos,
            self.add_bos,
            self.add_eos,
            self.nfc,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two shapes this file's pieces come in: literal specials, and byte-space text.
    #[test]
    fn byte_space_pieces_decode_to_bytes() {
        let raw = "\u{0131}"; // the byte 0x8F, stored as U+0131
        assert_eq!(text::from_byte_space(raw.as_bytes()), vec![0x8F]);
    }
}
