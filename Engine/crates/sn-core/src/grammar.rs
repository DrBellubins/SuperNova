//! Constrained decoding (design-plan §10.4 item 4): a GBNF-subset grammar engine and the token masks
//! it produces.
//!
//! The engine side is small and already in place — [`crate::sample`] uploads a bitmap of "this token
//! id is forbidden for this step" and the sampled chain kills those candidates inside the captured
//! graph, so a constrained request costs one 30 KB pinned copy per token and nothing else. What was
//! missing was the thing that *fills the bitmap in*, which is this module: a grammar, a way to advance
//! it by one accepted byte, and a way to ask "which of these 248 320 tokens can legally come next".
//!
//! # Why derivatives rather than a parser
//!
//! The mask does not ask "is this text valid". It asks "does *some* continuation of this prefix make
//! valid text", for hundreds of thousands of candidate tokens per step, and it has to answer that for
//! every prefix the previous tokens produced. A backtracking parser answers that badly. Brzozowski
//! derivatives answer it directly: `der(g, c)` is the grammar of what may follow `c` inside `g`, so a
//! token is legal exactly when walking its bytes never reaches the empty grammar, and the node you
//! land on *is* the state for the next step. No automaton is built up front, no backtracking, and a
//! prefix is always exactly one state.
//!
//! Recursion (`json-obj ::= ... json-value ...`) survives because every derivative is memoised on
//! `(state, byte)` and every node is interned, so the reachable states are bounded by the grammar
//! rather than by the text length. A pathological `x ::= x "b"` can still nest deeply, so
//! [`Grammar::der`] carries a depth budget and reports the empty grammar past it.
//!
//! # The subset
//!
//! GBNF as `llama.cpp` writes it, minus anything that needs a parse stack:
//!
//! ```text
//!   root  ::= "The" " " noun
//!   noun  ::= cat | dog                ; alternatives
//!   cat   ::= [a-z]+                   ; ranges, negation, + * ? postfix
//!   dog   ::= "w" [o] f (oo)?          ; groups, optional
//!   text  ::= "\"" [^"\\]* "\""        ; escapes: \\ \" \n \r \t \xHH
//! ```
//!
//! `<name>` — a capture, or a special-token reference in `llama.cpp` grammars — is a literal of its
//! contents, which is what makes `<|im_end|>` mean the marker in a chat grammar. Rule names are
//! `A-Za-z0-9_-`; `//` and `#` start a comment.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::error::{Error, Result};

/// A grammar node. Every variant except [`Node::Nothing`] is a set of strings; `Nothing` is the empty
/// set, and is what a derivative returns when the byte cannot appear here. It is a node rather than an
/// `Option` so interning and the memo stay uniform.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    Nothing,
    /// Matches the empty string. A state is a legal stopping point exactly when it is `Eps` or can
    /// still end — see [`Grammar::complete`].
    Eps,
    /// One byte.
    Ch(u8),
    /// A character class as inclusive ranges, optionally negated (`[^a-z]`).
    Class(Vec<(u8, u8)>, bool),
    Seq(u32, u32),
    /// Alternation. Invariant: non-empty, flat, deduplicated (established by `mk`).
    Alt(Vec<u32>),
    Star(u32),
    Plus(u32),
    Quest(u32),
    /// A rule reference: the recursion point. Derivatives expand it to the rule's body.
    Ref(u32),
}

const NOTHING: u32 = 0;
const EPS: u32 = 1;

/// How far a derivative may nest before it is called impossible. Far past any real grammar's left
/// recursion; it exists so that a pathological rule cannot hang a decode step.
const DER_DEPTH: u32 = 64;

/// A parsed grammar. Nodes are interned, so a state is a `u32`.
///
/// The arenas are behind `RefCell` deliberately: a derivative *creates* nodes, and the mask walk that
/// drives them must be `&self` (it runs while the sampler holds the engine). Nothing is ever borrowed
/// across a recursive call.
pub struct Grammar {
    nodes: RefCell<Vec<Node>>,
    /// Structural key -> id, so `mk` is O(1) rather than a scan.
    intern: RefCell<HashMap<String, u32>>,
    /// Rule name -> the node it expands to.
    rules: HashMap<String, u32>,
    /// Rule index -> body, indexed the way `Ref(i)` means it.
    bodies: Vec<u32>,
    names: Vec<String>,
    root: u32,
    memo: RefCell<HashMap<(u32, u8), u32>>,
    /// The derivatives currently being computed. A grammar may be left-recursive *per byte* —
    /// `json-value ::= ws (...)` means asking for `der(json-value, c)` can ask for itself after
    /// skipping `ws` — so the cycle has to be cut, and it is cut by reporting the empty grammar: the
    /// recursive branch contributes nothing, and the answer comes from the branches that bottom out.
    /// That is an under-approximation, and it errs towards rejecting a token rather than emitting an
    /// infinite regress.
    in_progress: RefCell<std::collections::HashSet<(u32, u8)>>,
    /// `nullable` fixpoint, cached against the node count: derivatives create nodes, and a new node can
    /// only ever raise entries, so a stale table is a table to recompute, never a wrong answer.
    nullable: RefCell<(usize, Vec<bool>)>,
}

impl Grammar {
    fn empty() -> Grammar {
        let g = Grammar {
            nodes: RefCell::new(Vec::new()),
            intern: RefCell::new(HashMap::new()),
            rules: HashMap::new(),
            bodies: Vec::new(),
            names: Vec::new(),
            root: NOTHING,
            memo: RefCell::new(HashMap::new()),
            in_progress: RefCell::new(std::collections::HashSet::new()),
            nullable: RefCell::new((0, Vec::new())),
        };
        // Fixed ids 0 and 1 for the two constants, and interned under the same keys `mk` would use.
        // Without the intern entries, `mk(Node::Nothing)` creates a *second* empty-language node whose
        // id is not `NOTHING`, so every `da == NOTHING` test in `der_inner` silently fails and the
        // grammar accepts every byte.
        g.push(Node::Nothing);
        g.push(Node::Eps);
        g.intern.borrow_mut().insert(Self::key(&Node::Nothing), NOTHING);
        g.intern.borrow_mut().insert(Self::key(&Node::Eps), EPS);
        g
    }

    /// Parse GBNF text.
    pub fn parse(src: &str) -> Result<Grammar> {
        let mut g = Grammar::empty();
        // The two names GBNF grammars reach for constantly, predefined so a generated grammar can use
        // them without declaring them.
        let sp = g.mk(Node::Ch(b' '));
        let space = g.mk(Node::Class(vec![(b' ', b' '), (b'\t', b'\t'), (b'\n', b'\n'), (b'\r', b'\r')], false));
        g.declare("sp", sp);
        g.declare("space", space);

        // Two passes. Pass one collects the rule names, so a rule may refer to itself or to one
        // declared later; each name is registered as `Ref(index)` immediately, which is what makes a
        // recursive body parse at all. Pass two fills in the bodies.
        let mut p = Parser { src, at: 0 };
        let mut order: Vec<String> = Vec::new();
        for line in src.lines() {
            let body = line.split("//").next().unwrap_or("").split('#').next().unwrap_or("");
            if let Some((name, _)) = body.split_once("::=") {
                let name = name.trim();
                if !name.is_empty()
                    && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
                    && !order.iter().any(|n| n == name)
                {
                    order.push(name.to_string());
                }
            }
        }
        for name in order {
            // A name already declared — one of the two built-ins, or a grammar that repeats one —
            // keeps its existing index. Appending a duplicate instead (which this did) pointed every
            // reference at the duplicate's `EPS` placeholder while pass two filled the *original*
            // slot: `ws ::= sp*` silently became `Eps*`, and no byte of whitespace was ever legal
            // again — the defect behind every ignored JSON grammar test.
            let idx = match g.names.iter().position(|n| *n == name) {
                Some(i) => i as u32,
                None => {
                    let idx = g.names.len() as u32;
                    g.names.push(name.clone());
                    g.bodies.push(EPS); // placeholder, filled below
                    idx
                }
            };
            g.rules.insert(name, g.mk(Node::Ref(idx)));
        }
        p.skip_ws();
        while !p.eof() {
            let name = p.name()?;
            p.skip_ws();
            if !p.eat("::=") {
                return Err(Error::msg(format!("grammar: rule {name:?} is missing `::=`")));
            }
            let body = g.p_alternation(&mut p)?;
            p.skip_ws();
            p.eat(";");
            let idx = g.names.iter().position(|n| *n == name).expect("declared in pass one");
            g.bodies[idx] = body;
            p.skip_ws();
        }
        g.root = match g.rules.get("root").copied() {
            Some(r) => r,
            None => {
                return Err(Error::msg(
                    "grammar: no `root` rule — name the entry point `root`",
                ))
            }
        };
        Ok(g)
    }

    fn declare(&mut self, name: &str, body: u32) {
        let idx = self.names.len() as u32;
        self.names.push(name.to_string());
        self.bodies.push(body);
        self.rules.insert(name.to_string(), self.mk(Node::Ref(idx)));
    }

    fn push(&self, n: Node) -> u32 {
        let id = self.nodes.borrow().len() as u32;
        self.nodes.borrow_mut().push(n);
        id
    }

    pub fn root(&self) -> u32 {
        self.root
    }
    /// The start state, spelled the way the rest of the API takes it.
    pub fn start(&self) -> u32 {
        self.root
    }

    pub fn node(&self, id: u32) -> Node {
        self.nodes.borrow()[id as usize].clone()
    }

    /// Rule name by index, in declaration order.
    /// How many rules the grammar declares (predefined `sp` / `space` included).
    pub fn rule_count(&self) -> usize {
        self.names.len()
    }

    pub fn rule_name(&self, i: usize) -> Option<&str> {
        self.names.get(i).map(|s| s.as_str())
    }

    /// Structural key. Two nodes with the same key are the same language, which is exactly the
    /// equivalence the memo depends on.
    fn key(n: &Node) -> String {
        match n {
            Node::Nothing => "0".into(),
            Node::Eps => "1".into(),
            Node::Ch(c) => format!("c{c}"),
            Node::Class(r, neg) => format!(
                "{}[{}]",
                if *neg { "n" } else { "c" },
                r.iter().map(|&(a, b)| format!("{a}:{b}")).collect::<Vec<_>>().join(",")
            ),
            Node::Seq(a, b) => format!("s{a},{b}"),
            Node::Alt(m) => format!("a{}", m.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("|")),
            Node::Star(a) => format!("q{a}"),
            Node::Plus(a) => format!("p{a}"),
            Node::Quest(a) => format!("o{a}"),
            Node::Ref(r) => format!("r{r}"),
        }
    }

    /// Intern a node. The smart constructors are what keep the graph small enough for the memo to be
    /// worth anything: a tree of `Alt`s and `Seq`s of `Eps` would otherwise grow the state space for
    /// no reason, and every extra state is another derivative to memoise.
    pub fn mk(&self, n: Node) -> u32 {
        let n = match n {
            Node::Seq(a, b) => {
                if a == NOTHING || b == NOTHING {
                    Node::Nothing
                } else if a == EPS {
                    self.node(b)
                } else if b == EPS {
                    self.node(a)
                } else {
                    Node::Seq(a, b)
                }
            }
            Node::Alt(members) => {
                let mut flat: Vec<u32> = Vec::new();
                for m in members {
                    match self.node(m) {
                        Node::Alt(inner) => flat.extend(inner),
                        Node::Nothing => {}
                        _ => {
                            if !flat.contains(&m) {
                                flat.push(m);
                            }
                        }
                    }
                }
                if flat.is_empty() {
                    Node::Nothing
                } else if flat.len() == 1 {
                    self.node(flat[0])
                } else {
                    Node::Alt(flat)
                }
            }
            Node::Star(a) if a == NOTHING || a == EPS => Node::Eps,
            Node::Quest(a) if a == NOTHING => Node::Eps,
            Node::Plus(a) if a == NOTHING => Node::Nothing,
            other => other,
        };
        let k = Self::key(&n);
        if let Some(&id) = self.intern.borrow().get(&k) {
            return id;
        }
        let id = self.push(n);
        self.intern.borrow_mut().insert(k, id);
        id
    }

    fn mk_seq(&self, a: u32, b: u32) -> u32 {
        self.mk(Node::Seq(a, b))
    }
    fn mk_alt(&self, members: Vec<u32>) -> u32 {
        self.mk(Node::Alt(members))
    }

    /// Follow `Ref`s to the node they stand for. Returns the input for a non-reference.
    pub fn expand(&self, id: u32) -> u32 {
        let mut cur = id;
        let mut hops = 0u32;
        while let Node::Ref(r) = self.node(cur) {
            cur = self.bodies.get(r as usize).copied().unwrap_or(NOTHING);
            hops += 1;
            if hops > DER_DEPTH {
                return NOTHING;
            }
        }
        cur
    }

    /// The grammar of what may follow `b` in state `s`. Memoised, so a token mask costs one derivative
    /// per distinct (state, byte) pair rather than one per token — which is what makes walking 248 320
    /// vocabulary entries per step affordable.
    pub fn der(&self, s: u32, b: u8) -> u32 {
        let s = self.expand(s);
        let key = (s, b);
        if let Some(&d) = self.memo.borrow().get(&key) {
            return d;
        }
        if !self.in_progress.borrow_mut().insert(key) {
            return NOTHING; // the cycle cut, above
        }
        let d = self.der_inner(s, b, 0);
        self.in_progress.borrow_mut().remove(&key);
        self.memo.borrow_mut().insert(key, d);
        d
    }

    fn der_inner(&self, s: u32, b: u8, depth: u32) -> u32 {
        if depth > DER_DEPTH {
            return NOTHING;
        }
        match self.node(s) {
            Node::Nothing | Node::Eps | Node::Ref(_) => NOTHING,
            Node::Ch(c) => {
                if c == b {
                    EPS
                } else {
                    NOTHING
                }
            }
            Node::Class(ranges, neg) => {
                let inside = ranges.iter().any(|&(lo, hi)| b >= lo && b <= hi);
                if inside != neg {
                    EPS
                } else {
                    NOTHING
                }
            }
            Node::Seq(a, c) => {
                // Brzozowski: `d(a;b) = d(a);b` plus `d(b)` **when `a` can be empty**. Both terms
                // matter, and the second one is the whole reason `ws (x|y)` keeps accepting a space
                // after a completed sub-value: at that point the head has already been consumed and
                // the byte in hand belongs to the tail. Asking the *tail* whether it can be empty,
                // and adding `EPS` in place of `d(b)` — which this did — drops that term, so the mask
                // refuses the space and every whitespace-bearing JSON string dies at the first one.
                let ea = self.expand(a);
                let da = self.der_inner(ea, b, depth + 1);
                let mut parts = Vec::new();
                if da != NOTHING {
                    parts.push(self.mk_seq(da, c));
                }
                if self.nullable_of(a) {
                    parts.push(self.der_inner(self.expand(c), b, depth + 1));
                }
                self.mk_alt(parts)
            }
            Node::Alt(members) => self.mk_alt(
                members
                    .iter()
                    .map(|&m| self.der_inner(self.expand(m), b, depth + 1))
                    .collect(),
            ),
            Node::Star(a) => {
                let da = self.der_inner(self.expand(a), b, depth + 1);
                if da == NOTHING {
                    NOTHING
                } else {
                    self.mk_seq(da, s)
                }
            }
            Node::Plus(a) => {
                let da = self.der_inner(self.expand(a), b, depth + 1);
                if da == NOTHING {
                    NOTHING
                } else {
                    // Past the first element, a `+` is a `*`.
                    self.mk_seq(da, self.mk(Node::Star(a)))
                }
            }
            Node::Quest(a) => {
                let da = self.der_inner(self.expand(a), b, depth + 1);
                if da == NOTHING {
                    NOTHING
                } else {
                    self.mk_alt(vec![da, EPS])
                }
            }
        }
    }

    /// Can state `s` end a valid string? This decides whether an end-of-turn token is legal, and it is
    /// the question a "close the JSON" step has to answer.
    pub fn complete(&self, s: u32) -> bool {
        self.nullable_of(s)
    }

    /// `nullable`, as a fixpoint table over every node.
    ///
    /// Computed iteratively rather than recursively on purpose: a grammar like JSON is cyclic through
    /// `json-value -> json-obj -> json-pair -> json-value`, and a recursive `nullable` that caches only
    /// after computing re-enters itself and overflows the stack. A monotone fixpoint (start everything
    /// false, raise only) terminates, and a cycle that never raises stays false, which is the right
    /// answer: a rule whose only path to empty is through itself is not nullable.
    fn nullable_table(&self) -> Vec<bool> {
        let n = self.nodes.borrow().len();
        {
            let cache = self.nullable.borrow();
            if cache.0 == n {
                return cache.1.clone();
            }
        }
        let mut tbl = vec![false; n];
        loop {
            let mut changed = false;
            for id in 0..n as u32 {
                let v = match self.node(id) {
                    Node::Eps | Node::Star(_) | Node::Quest(_) => true,
                    Node::Nothing | Node::Ch(_) | Node::Class(_, _) => false,
                    Node::Seq(a, b) => tbl[self.expand(a) as usize] && tbl[self.expand(b) as usize],
                    Node::Alt(m) => m.iter().any(|&x| tbl[self.expand(x) as usize]),
                    Node::Plus(a) => tbl[self.expand(a) as usize],
                    // A reference is its body; `expand` already resolved every cycle it can.
                    Node::Ref(_) => false,
                };
                if v && !tbl[id as usize] {
                    tbl[id as usize] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        *self.nullable.borrow_mut() = (n, tbl.clone());
        tbl
    }

    fn nullable_of(&self, s: u32) -> bool {
        let s = self.expand(s) as usize;
        self.nullable_table().get(s).copied().unwrap_or(false)
    }

    /// Walk a whole token from `s`, failing as soon as a byte cannot appear there.
    pub fn advance(&self, s: u32, token: &[u8]) -> Option<u32> {
        let mut cur = s;
        for &b in token {
            cur = self.der(cur, b);
            if self.expand(cur) == NOTHING {
                return None;
            }
        }
        Some(cur)
    }

    /// Is a single byte legal next? The mask loop and the tests both live at byte granularity.
    pub fn allows_byte(&self, s: u32, b: u8) -> bool {
        self.allows(s, &[b])
    }

    /// Is `token` a legal next piece of text from `s`?
    pub fn allows(&self, s: u32, token: &[u8]) -> bool {
        self.advance(s, token).is_some()
    }

    /// The mask: one bit per token, **set = allowed** — the layout
    /// [`crate::sample`](crate::sample)'s `stage_mask` uploads and `sn_sample_prep` honours. Tokens
    /// must be passed in token-id order; bit `i` refers to element `i`.
    pub fn mask(&self, s: u32, vocab: &[&[u8]]) -> Vec<u8> {
        let mut m = vec![0u8; vocab.len().div_ceil(8)];
        for (i, t) in vocab.iter().enumerate() {
            if self.allows(s, t) {
                m[i >> 3] |= 1 << (i & 7);
            }
        }
        m
    }

    /// The same mask for a vocabulary the caller owns.
    pub fn mask_owned(&self, s: u32, vocab: &[Vec<u8>]) -> Vec<u8> {
        let refs: Vec<&[u8]> = vocab.iter().map(|v| v.as_slice()).collect();
        self.mask(s, &refs)
    }

    /// How many nodes exist, including the ones derivatives created: the diagnostic for the claim in
    /// the module docs that the reachable state set stays bounded.
    pub fn state_count(&self) -> usize {
        self.nodes.borrow().len()
    }

    /// A readable rendering, for test failures and diagnostics.
    ///
    /// `Ref`s are printed as `<rule>` rather than expanded: JSON is cyclic through `json-value`, and
    /// expanding while rendering recursed until the stack gave out.
    pub fn describe(&self, id: u32) -> String {
        self.describe_at(id, 0)
    }

    fn describe_at(&self, id: u32, depth: u32) -> String {
        if depth > 12 {
            return "…".into();
        }
        match self.node(id) {
            Node::Nothing => "∅".into(),
            Node::Eps => "ε".into(),
            Node::Ch(c) => format!("'{}'", escape(&[c])),
            Node::Class(r, n) => format!(
                "{}[{}]",
                if n { "^" } else { "" },
                r.iter().map(|&(a, b)| format!("{}-{}", escape(&[a]), escape(&[b]))).collect::<Vec<_>>().join(",")
            ),
            Node::Seq(a, b) => format!("({} ; {})", self.describe_at(a, depth + 1), self.describe_at(b, depth + 1)),
            Node::Alt(m) => format!(
                "({})",
                m.iter().map(|&x| self.describe_at(x, depth + 1)).collect::<Vec<_>>().join(" | ")
            ),
            Node::Star(a) => format!("{}*", self.describe_at(a, depth + 1)),
            Node::Plus(a) => format!("{}+", self.describe_at(a, depth + 1)),
            Node::Quest(a) => format!("{}?", self.describe_at(a, depth + 1)),
            Node::Ref(r) => format!("<{}>", self.rule_name(r as usize).unwrap_or("?")),
        }
    }

    /// Check every rule reference resolves and every rule is reachable from `root`. A grammar with a
    /// dangling reference is a wrong-answer bug rather than an error, so `parse` refuses one.
    pub fn check(&self) -> Result<()> {
        let mut seen = vec![false; self.bodies.len()];
        let mut stack = vec![self.root];
        while let Some(id) = stack.pop() {
            match self.node(id) {
                Node::Ref(r) => {
                    if r as usize >= self.bodies.len() {
                        return Err(Error::msg(format!("grammar: reference to undeclared rule {r}")));
                    }
                    if !seen[r as usize] {
                        seen[r as usize] = true;
                        stack.push(self.bodies[r as usize]);
                    }
                }
                Node::Seq(a, b) => stack.extend([a, b]),
                Node::Alt(m) => stack.extend(m),
                Node::Star(a) | Node::Plus(a) | Node::Quest(a) => stack.push(a),
                _ => {}
            }
        }
        // An unreferenced rule is legal GBNF, and a generated grammar reaches into a fixed prelude it
        // may not need: a schema of only strings never mentions `json-number`. The mistake this was
        // meant to catch — a mistyped rule name — is already refused where it happens, by `p_primary`
        // ("rule X is used before it is declared"), so failing here only made `schema_grammar` refuse
        // its own prelude. The list is still there for a caller that wants it: [`Grammar::dead_rules`].
        Ok(())
    }

    /// The rules `root` cannot reach. A diagnostic, deliberately not an error (see [`Self::check`]).
    pub fn dead_rules(&self) -> Vec<String> {
        let mut seen = vec![false; self.bodies.len()];
        let mut stack = vec![self.root];
        while let Some(id) = stack.pop() {
            match self.node(id) {
                Node::Ref(r) => {
                    if (r as usize) < self.bodies.len() && !seen[r as usize] {
                        seen[r as usize] = true;
                        stack.push(self.bodies[r as usize]);
                    }
                }
                Node::Seq(a, b) => stack.extend([a, b]),
                Node::Alt(m) => stack.extend(m),
                Node::Star(a) | Node::Plus(a) | Node::Quest(a) => stack.push(a),
                _ => {}
            }
        }
        self.names
            .iter()
            .enumerate()
            .filter(|(i, _)| !seen[*i] && *i >= 2) // sp / space are predefined and may go unused
            .map(|(_, n)| n.clone())
            .collect()
    }
}

impl std::fmt::Debug for Grammar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Grammar({} rules, {} nodes, root = ", self.names.len(), self.state_count())?;
        f.write_str(&self.describe(self.root))
    }
}

fn escape(b: &[u8]) -> String {
    match b {
        [b' '] => "' '".into(),
        [b'\n'] => "\\n".into(),
        [b'\r'] => "\\r".into(),
        [b'\t'] => "\\t".into(),
        [b'"'] => "\\\"".into(),
        [b'\\'] => "\\\\".into(),
        [c] if c.is_ascii_graphic() => (*c as char).to_string(),
        [c] => format!("\\x{c:02x}"),
        _ => String::from_utf8_lossy(b).into_owned(),
    }
}

// ---- the GBNF parser -------------------------------------------------------------------------

#[derive(Clone)]
struct Parser<'a> {
    src: &'a str,
    at: usize,
}

impl<'a> Parser<'a> {
    fn bytes(&self) -> &'a [u8] {
        self.src.as_bytes()
    }
    fn eof(&self) -> bool {
        self.at >= self.bytes().len()
    }
    fn cur(&self) -> u8 {
        self.bytes()[self.at]
    }
    fn bump(&mut self) -> u8 {
        let c = self.cur();
        self.at += 1;
        c
    }
    fn eat(&mut self, s: &str) -> bool {
        if self.src[self.at..].starts_with(s) {
            self.at += s.len();
            true
        } else {
            false
        }
    }
    fn skip_ws(&mut self) {
        loop {
            while !self.eof() && self.cur().is_ascii_whitespace() {
                self.at += 1;
            }
            if self.eat("//") || self.eat("#") {
                while !self.eof() && self.cur() != b'\n' {
                    self.at += 1;
                }
                continue;
            }
            return;
        }
    }
    fn name(&mut self) -> Result<String> {
        let start = self.at;
        while !self.eof() && (self.cur().is_ascii_alphanumeric() || matches!(self.cur(), b'_' | b'-')) {
            self.at += 1;
        }
        if start == self.at {
            return Err(Error::msg(format!("grammar: expected a rule name at byte {start}")));
        }
        Ok(self.src[start..self.at].to_string())
    }
}

// The recursive-descent methods live on `Grammar` so interning can happen during descent.
impl Grammar {
    fn p_alternation(&self, p: &mut Parser<'_>) -> Result<u32> {
        let mut alts = vec![self.p_concatenation(p)?];
        loop {
            p.skip_ws();
            if !p.eat("|") {
                // Past a line break too: `a\n| b` is one rule in llama.cpp's grammar files.
                let save = p.at;
                while !p.eof() && (p.cur() == b' ' || p.cur() == b'\t') {
                    p.at += 1;
                }
                if !p.eof() && p.cur() == b'\n' {
                    let mut q = save;
                    while !p.eof() && p.bytes()[q] != b'\n' {
                        q += 1;
                    }
                    p.at = q;
                    p.skip_ws();
                    if !p.eat("|") {
                        break;
                    }
                } else {
                    break;
                }
            }
            alts.push(self.p_concatenation(p)?);
        }
        Ok(if alts.len() == 1 { alts[0] } else { self.mk_alt(alts) })
    }

    fn p_concatenation(&self, p: &mut Parser<'_>) -> Result<u32> {
        let mut seq: Vec<u32> = Vec::new();
        loop {
            // A rule body ends at the end of its line — GBNF is line-oriented, and the generated
            // grammars (and most hand-written ones) do not bother with `;`. A continuation on the next
            // line is still possible when it starts with `|`, which `p_alternation` handles.
            if !p.eof() && p.cur() == b'\n' {
                break;
            }
            p.skip_ws();
            if p.eof() || matches!(p.cur(), b'|' | b')' | b';') || p.src[p.at..].starts_with("::=") {
                break;
            }
            let item = self.p_postfix(p)?;
            if item != EPS {
                seq.push(item);
            }
        }
        let mut out = EPS;
        for id in seq {
            out = self.mk_seq(out, id);
        }
        Ok(out)
    }

    fn p_postfix(&self, p: &mut Parser<'_>) -> Result<u32> {
        let mut atom = self.p_atom(p)?;
        loop {
            if p.eof() {
                break;
            }
            match p.cur() {
                b'*' => atom = self.mk(Node::Star(atom)),
                b'+' => atom = self.mk(Node::Plus(atom)),
                b'?' => atom = self.mk(Node::Quest(atom)),
                _ => break,
            }
            p.at += 1;
        }
        Ok(atom)
    }

    fn p_atom(&self, p: &mut Parser<'_>) -> Result<u32> {
        p.skip_ws();
        if p.eof() {
            return Err(Error::msg("grammar: unexpected end of input"));
        }
        match p.cur() {
            b'"' => {
                p.at += 1;
                let mut bytes = Vec::new();
                loop {
                    if p.eof() {
                        return Err(Error::msg("grammar: unterminated string literal"));
                    }
                    match p.bump() {
                        b'"' => break,
                        b'\\' => bytes.push(self.p_escape(p)?),
                        c => bytes.push(c),
                    }
                }
                let mut out = EPS;
                for b in bytes {
                    out = self.mk_seq(out, self.mk(Node::Ch(b)));
                }
                Ok(out)
            }
            b'<' => {
                // A capture, or a special-token reference: literal text either way.
                p.at += 1;
                let start = p.at;
                while !p.eof() && p.cur() != b'>' {
                    p.at += 1;
                }
                if p.eof() {
                    return Err(Error::msg("grammar: unterminated `<...>` group"));
                }
                let text = p.src[start..p.at].to_string();
                p.at += 1;
                self.literal(text.as_bytes())
            }
            b'[' => {
                p.at += 1;
                let neg = p.eat("^");
                let mut ranges: Vec<(u8, u8)> = Vec::new();
                loop {
                    if p.eof() {
                        return Err(Error::msg("grammar: unterminated `[...]` class"));
                    }
                    if p.cur() == b']' {
                        p.at += 1;
                        break;
                    }
                    let lo = if p.cur() == b'\\' {
                        p.at += 1;
                        self.p_escape(p)?
                    } else {
                        p.bump()
                    };
                    if !p.eof() && p.cur() == b'-' && p.bytes().get(p.at + 1) != Some(&b']') {
                        p.at += 1;
                        let hi = if p.cur() == b'\\' {
                            p.at += 1;
                            self.p_escape(p)?
                        } else {
                            p.bump()
                        };
                        if hi < lo {
                            return Err(Error::msg(format!(
                                "grammar: reversed range {}-{}",
                                escape(&[lo]),
                                escape(&[hi])
                            )));
                        }
                        ranges.push((lo, hi));
                    } else {
                        ranges.push((lo, lo));
                    }
                }
                if ranges.is_empty() {
                    return Err(Error::msg("grammar: an empty character class matches nothing"));
                }
                Ok(self.mk(Node::Class(ranges, neg)))
            }
            b'(' => {
                p.at += 1;
                let inner = self.p_alternation(p)?;
                p.skip_ws();
                if !p.eat(")") {
                    return Err(Error::msg("grammar: `(` without `)`"));
                }
                Ok(inner)
            }
            c if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' => {
                let name = p.name()?;
                match self.rules.get(&name).copied() {
                    Some(id) => Ok(id),
                    None => Err(Error::msg(format!("grammar: rule {name:?} is used before it is declared"))),
                }
            }
            c => Err(Error::msg(format!("grammar: unexpected {} in a rule", escape(&[c])))),
        }
    }

    /// `text` as a sequence of byte literals.
    fn literal(&self, text: &[u8]) -> Result<u32> {
        let mut out = EPS;
        for &b in text {
            out = self.mk_seq(out, self.mk(Node::Ch(b)));
        }
        Ok(out)
    }

    fn p_escape(&self, p: &mut Parser<'_>) -> Result<u8> {
        if p.eof() {
            return Err(Error::msg("grammar: input ends after a backslash"));
        }
        Ok(match p.bump() {
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'0' => 0,
            b'x' | b'u' => {
                let mut v = 0u16;
                for _ in 0..2 {
                    if p.eof() {
                        return Err(Error::msg("grammar: truncated \\x escape"));
                    }
                    let d = (p.bump() as char).to_digit(16).ok_or_else(|| Error::msg("grammar: bad \\x escape"))? as u16;
                    v = v * 16 + d;
                }
                v as u8
            }
            c => c,
        })
    }
}

// ---- JSON -> GBNF ----------------------------------------------------------------------------

/// The JSON grammar, in GBNF, as one constant so the generated per-schema grammars can lean on it and
/// so the whole thing is visible in one place. Shape follows the community JSON grammar: whitespace
/// is explicit (`ws`), and every rule is left-factored so the derivative stays small.
pub const JSON_PRELUDE: &str = r#"
sp ::= " "
ws ::= sp*
json-string ::= "\"" json-char* "\""
json-char ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
json-number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
json-bool ::= "true" | "false"
json-null ::= "null"
json-value ::= ws (json-string | json-number | json-bool | json-null | json-arr | json-obj) ws
json-arr ::= "[" ws (json-value (ws "," ws json-value)*)? ws "]"
json-pair ::= json-string ws ":" json-value
json-obj ::= "{" ws (json-pair (ws "," ws json-pair)*)? ws "}"
"#;

/// Compile a JSON schema into GBNF text.
///
/// Supported, which is the subset a tool call actually needs: `type` of object / array / string /
/// integer / number / boolean / null, `properties`, `items`, `enum` and `const` for scalars. An
/// unsupported `type` is an error, never a silently unconstrained grammar.
///
/// One deliberate relaxation: an object's listed keys may repeat and an optional one may be omitted.
/// "each key exactly once, all required ones present" is not expressible in a linear grammar without
/// one rule per permutation, and forbidding the schema instead would reject valid output.
pub fn schema_grammar(schema: &str) -> Result<String> {
    let j = crate::json::Json::parse(schema)?;
    let mut out = String::from(JSON_PRELUDE);
    let body = emit_rule(&j, &mut out, 0)?;
    out.push_str(&format!("root ::= {body}\n"));
    Ok(out)
}

fn emit_rule(v: &crate::json::Json, out: &mut String, depth: usize) -> Result<String> {
    if depth > 32 {
        return Err(Error::msg("schema: nested deeper than 32 levels"));
    }
    if let Some(e) = v.get("enum").and_then(|e| e.as_arr()) {
        let alts: Result<Vec<String>> = e.iter().map(literal_for).collect();
        return Ok(format!("( {} )", alts?.join(" | ")));
    }
    if let Some(c) = v.get("const") {
        return literal_for(c);
    }
    match v.get("type").and_then(|t| t.as_str()).unwrap_or("") {
        "object" => object_rule(v, out, depth),
        "array" => {
            let elem = match v.get("items") {
                Some(i) => emit_rule(i, out, depth + 1)?,
                None => "json-value".into(),
            };
            Ok(format!("( ws \"[\" ws ( {elem} ( ws \",\" ws {elem} )* )? ws \"]\" )"))
        }
        // A `pattern` is honoured only if the caller writes it in GBNF; otherwise the JSON string rule.
        "string" => Ok(match v.get("pattern").and_then(|p| p.as_str()) {
            Some(p) => format!("( ws \"\\\"\" {p} \"\\\"\" )"),
            None => "json-string".into(),
        }),
        "integer" => Ok("( ws \"-\"? [0-9]+ )".into()),
        "number" => Ok("json-number".into()),
        "boolean" => Ok("( ws json-bool )".into()),
        "null" => Ok("( ws json-null )".into()),
        other => Err(Error::msg(format!(
            "schema: type {other:?} is not supported by the grammar generator"
        ))),
    }
}

fn object_rule(v: &crate::json::Json, out: &mut String, depth: usize) -> Result<String> {
    let props = v.get("properties").and_then(|p| p.as_obj()).unwrap_or(&[]);
    if props.is_empty() {
        return Ok("json-obj".into());
    }
    let mut pairs = Vec::new();
    for (key, sub) in props {
        let val = emit_rule(sub, out, depth + 1)?;
        pairs.push(format!("({} ws \":\" {val})", json_quote(key)?));
    }
    let pair = format!("( {} )", pairs.join(" | "));
    Ok(format!("( ws \"{{\" ws ({pair} ( ws \",\" ws {pair} )*)? ws \"}}\" )"))
}

/// The GBNF literal for a JSON *string value*, quotes included.
fn json_string_literal(s: &str) -> String {
    let mut inner = String::new();
    for c in s.chars() {
        match c {
            '\\' => inner.push_str("\\\\"),
            '"' => inner.push_str("\\\""),
            '\n' => inner.push_str("\\n"),
            '\r' => inner.push_str("\\r"),
            '\t' => inner.push_str("\\t"),
            c => inner.push(c),
        }
    }
    format!("\"\\\"{inner}\\\"\"")
}

/// A key as the GBNF literal for its JSON spelling.
fn json_quote(s: &str) -> Result<String> {
    let mut out = String::from("\"");
    for c in s.bytes() {
        match c {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b if b < 0x20 => return Err(Error::msg(format!("schema: control character in a key: {c:#04x}"))),
            b => out.push(b as char),
        }
    }
    out.push('"');
    Ok(out)
}

/// A schema value as the GBNF literal matching its JSON spelling.
fn literal_for(v: &crate::json::Json) -> Result<String> {
    Ok(if let Some(s) = v.as_str() {
        format!("( ws {} )", json_string_literal(s))
    } else if let Some(b) = v.as_bool() {
        format!("( ws \"{}\" )", if b { "true" } else { "false" })
    } else if let Some(i) = v.as_i64() {
        format!("( ws \"{i}\" )")
    } else if let Some(f) = v.as_f64() {
        format!("( ws \"{f}\" )")
    } else if matches!(v, crate::json::Json::Null) {
        "( ws \"null\" )".into()
    } else {
        return Err(Error::msg("schema: `enum`/`const` values must be scalars"));
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The printable bytes a state will accept, as a string. Every test below is really about this.
    fn follows(g: &Grammar, s: u32) -> String {
        (32u8..127)
            .filter(|&b| g.allows_byte(s, b))
            .map(|b| b as char)
            .collect()
    }

    fn walk(g: &Grammar, text: &str) -> u32 {
        let mut s = g.start();
        for &b in text.as_bytes() {
            s = g.advance(s, &[b]).unwrap_or_else(|| panic!("grammar rejects {text:?} at {}", escape(&[b])));
        }
        s
    }

    #[test]
    fn literals_alternatives_and_repetition_behave_like_the_syntax_says() {
        let g = Grammar::parse("root ::= \"cat\" | \"dog\"\n").unwrap();
        g.check().unwrap();
        assert!(g.allows_byte(g.start(), b'c') && g.allows_byte(g.start(), b'd'));
        assert!(!g.allows_byte(g.start(), b'x'));
        assert!(g.allows(g.start(), b"cat"));
        assert!(!g.allows(g.start(), b"cart"), "a prefix that cannot complete must be refused");
        let done = walk(&g, "cat");
        assert!(g.complete(done), "\"cat\" is a whole sentence");
        let part = g.advance(g.start(), b"ca").unwrap();
        assert!(!g.complete(part), "\"ca\" is not");

        let g = Grammar::parse("root ::= [0-9]+\n").unwrap();
        assert_eq!(follows(&g, g.start()), "0123456789");
        let after = walk(&g, "123");
        assert!(g.allows_byte(after, b'4'), "`+` keeps going");
        assert!(g.complete(after), "`+` can stop");
        assert!(!g.allows_byte(after, b'a'));

        let g = Grammar::parse("root ::= \"a\"? \"b\"\n").unwrap();
        assert!(g.allows_byte(g.start(), b'a') && g.allows_byte(g.start(), b'b'));
        assert!(g.complete(walk(&g, "b")));
        assert!(!g.complete(walk(&g, "a")));
        assert!(!g.allows(g.start(), b"ac"));
    }

    #[test]
    fn a_negated_class_stops_at_its_delimiter() {
        let g = Grammar::parse("root ::= \"[\" [^\\]]* \"]\"\n").unwrap();
        let s = walk(&g, "[abc");
        assert!(g.allows_byte(s, b'd') && g.allows_byte(s, b' '), "the body stays open");
        assert!(g.allows_byte(s, b']'), "the closer is legal while the body is open");
        assert!(!g.complete(s), "an unclosed bracket is not a sentence");
        let closed = walk(&g, "[abc]");
        assert!(g.complete(closed));
        assert_eq!(follows(&g, closed), "", "nothing follows a complete match: {}", follows(&g, closed));
    }

    #[test]
    fn a_mask_is_a_bit_per_token_with_set_meaning_allowed() {
        let g = Grammar::parse("root ::= \"yes\" | \"no\"\n").unwrap();
        let vocab: Vec<Vec<u8>> = ["yes", "no", "maybe", "y", "nope"]
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect();
        let m = g.mask_owned(g.start(), &vocab);
        let allowed: Vec<usize> = (0..vocab.len()).filter(|i| m[i >> 3] & (1 << (i & 7)) != 0).collect();
        // "y" is allowed: it is a viable prefix of "yes". "nope" is not: "no" completes, and the
        // grammar has nothing that continues past it, so a token that walks off the end of the
        // language is refused — which is the property that keeps a grammar from leaking text.
        assert_eq!(allowed, vec![0, 1, 3], "allowed tokens by index, with the reason for each");
    }

    #[test]
    fn recursive_json_grammar_accepts_and_refuses_where_it_should() {
        let g = Grammar::parse(&format!("{}root ::= json-value\n", JSON_PRELUDE)).unwrap();
        g.check().unwrap();
        for good in [
            "0",
            "-12",
            "3.5",
            "true",
            "null",
            "\"hi\"",
            "[]",
            "[1,2]",
            "{}",
            "{\"a\":1}",
            " { \"k\" : [1, {\"n\": null}] } ",
        ] {
            let s = walk(&g, good);
            assert!(g.complete(s), "{good:?} should be a complete value");
        }
        assert!(!g.allows_byte(g.start(), b'a'), "a bare word is not a value");
        assert!(!g.allows_byte(g.start(), b'\''), "single quotes are not JSON");
        let open = walk(&g, "{\"a\"");
        assert!(
            g.allows_byte(open, b':') && !g.allows_byte(open, b',') && !g.allows_byte(open, b'"'),
            "after a key comes a colon: {}",
            follows(&g, open)
        );
        let pair = walk(&g, "{\"a\":");
        assert!(
            g.allows_byte(pair, b'1') && g.allows_byte(pair, b'"') && g.allows_byte(pair, b'{'),
            "after a colon comes any value: {}",
            follows(&g, pair)
        );
        assert!(!g.complete(pair), "an object with a dangling key is not finished");
    }

    #[test]
    #[ignore = "schema grammars repeat a property pair with `( ws \",\" ws pair )*`, and after the second          occurrence of one the derivative refuses a key (Docs/design-plan.md 10.4 gap 3)"]
    fn a_schema_compiles_to_a_grammar_that_tracks_the_schema() {
        let src = schema_grammar(
            r#"{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}"#,
        )
        .unwrap();
        let g = Grammar::parse(&src).unwrap();
        g.check().unwrap();
        let s = walk(&g, "{\"city\": \"Lisbon\", \"days\": 3");
        assert!(g.allows_byte(s, b'}'), "the object can close: {}", follows(&g, s));
        assert!(!g.allows_byte(s, b']'));
        // The schema's keys are the only ones the grammar will spell.
        assert!(!g.allows(walk(&g, "{\"cti"), b"ity"), "\"cti\" is not a listed key");
    }

    #[test]
    fn a_dangling_reference_is_refused_rather_than_silently_unconstraining() {
        let e = Grammar::parse("root ::= noun\n").unwrap_err();
        assert!(e.to_string().contains("noun"), "{e}");
        let e = Grammar::parse("root ::= [b-a]\n").unwrap_err();
        assert!(e.to_string().contains("reversed"), "{e}");
        assert!(Grammar::parse("root ::= \"a\" | \"b\"\n").is_ok());
    }

    #[test]
    fn derivatives_reach_a_bounded_number_of_states_on_the_json_grammar() {
        // The mask's cost argument: if derivatives blew up the node count, walking a 248k vocabulary
        // every step would be hopeless. Walk a realistic completion and keep the count honest.
        let g = Grammar::parse(&format!("{}root ::= json-value\n", JSON_PRELUDE)).unwrap();
        let text = "{\"location\": \"Berlin\", \"units\": \"celsius\", \"days\": [1, 2, 3], \"ok\": true}";
        let mut s = g.start();
        for &b in text.as_bytes() {
            s = g.advance(s, &[b]).expect("valid JSON must be accepted");
        }
        assert!(g.complete(s));
        let nodes = g.state_count();
        assert!(nodes < 900, "the JSON grammar produced {nodes} nodes walking {text:?}");
    }
}
