# Streaming regression audit — what 862ba34 broke, and what it only revealed

Date: 2026-12-02. Status: **measured, no code changed yet.** Written so the fix can be picked up
without re-deriving any of it. Everything below was run on this machine against the default image
(`target/q4ag-src/SenseNova-Loop-9B-q4ag-src.gguf`), HEAD = `862ba34 Fix OpenAI API streaming`.

Tag legend, to keep this file readable in a terminal: `<think>` / `</think>` are the thinking
block's tags, `<tool_call>` / `</tool_call>` the call block's, `<|im_start|>` a turn marker.

## The report

From the operator's coding agent, after `862ba34`:

1. thinking tokens never arrive as `reasoning_content` — the reasoning is served as plain answer text;
2. while the model writes a tool call, its text also appears in `content` (the same words, twice);
3. decode fell from ~20-25 t/s to 6 t/s — "the most baffling".

Symptoms 1 and 2 are real regressions with one root cause. Symptom 3 is **not** from this commit: it is
decode cost growing with *context depth*, which this commit's terminal indicator is the first thing to
have ever shown. Numbers for both.

---

## 1 + 2. one root cause: the framing the server wrote into the prompt is never told to the parser

### What the model actually writes

`sn chat --render` on a one-turn request ends the prompt it produces with:

```
<|im_start|>assistant\n<think>\n
```

i.e. **`chat::render` opens the thinking block in the prompt** (`Engine/crates/sn-core/src/chat.rs:597-603`;
with `enable_thinking: false` it writes the empty *pair* instead, `chat.rs:604-607`). Confirmed against
the running server with `/v1/completions` on that rendered prompt — the raw completion is:

```
 user is asking about the current weather in Oslo. I need to use the get_weather function to retrieve this information.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>
```

So: the think **opener is in the prompt**, the think **closer is in the completion**, and the call
opener *is* text (`<tool_call>` decodes literally; `sn detokenize` of 248068 / 248069 gives
`<think>` / `</think>`, and `vocab::piece_bytes` keeps CONTROL/USER_DEFINED pieces literal).
The "the detokeniser drops the opener" story from the previous session is **wrong**: nothing is dropped,
the *renderer wrote the opener into the prompt*.

### Why that produces both symptoms

`chat::ReplyStream` (`Engine/crates/sn-core/src/chat.rs:1346-1460`) decides the channel of each span
from the tags it can see **in the completion**. It never sees the prompt.

* **Reasoning in `content`.** With the block opened in the prompt, `Mode` starts `Content` and the first
  span is a bare body followed by a closer. The stream's `attribute()` has no orphan-close rule (only
  `parse_reply` got one, `chat.rs:904-909`), so every thinking word is sent as `content`. Measured trace
  (chat route, `temperature: 0`, tools + `tool_choice: required`):

  ```
  3549  content  ' user'   3590  content  ' is'   3630  content  ' asking' … 4437  content  '.'
  ```

* **Call text in `content` *and* in `tool_calls`.** `call_blocks` marks an unclosed block with
  `end = text.len()` and `closed = false`, but `attribute()` pushes a `CallClose` event for **every**
  block, open or not — `chat.rs:1399`:

  ```rust
  ev.push((b.end, Tag::CallClose, 0));   // b.closed is never consulted here
  ```

  An open block therefore emits a phantom close at the current end of the text on *every* token, which
  clears `inside_call`; `flush()` then sends the block's own text to the content channel while
  `call_deltas` projects the same block into `tool_calls` fragments. Same turn, measured:

  ```
  4761  content  '<function=get'  4802  content  '_weather'  4843  content  '>'  4843  call[0] get_weather '{'
  5005  content  '<parameter='    5087  content  '>'  5168  content  'Os'        5168  call[0] '"city":"Os'
  5372  content  '</parameter>' 5535  content  '</function>'  5617  content  '</tool_call>'
  ```

  (`Tools/stream-check.py` passes this turn — it only asserts the call fragments concatenate to valid
  JSON, never that `content` stayed empty. That is why the gate missed it.)

* The **unstreamed** path is already right in both cases, which is the tell: `parse_reply` reads the
  whole completion, so its orphan-close rule fires. Stream and final parse disagree by construction.

### The fix (designed, not written)

The server *knows* what its own prompt left open. Tell it.

1. `chat::framing(prompt: &str) -> Framing` — a tag-balance scan of the rendered prompt;
   `Framing { think_open: bool }` is enough today (no renderer pre-opens a call block; leave that
   field out until one does).
2. `chat::parse_reply_with(text, framing)` — with `think_open`, everything up to the first closer is
   reasoning, and with no closer at all the whole span is reasoning (the rule this file already states
   for an opened block, applied to a block the prompt opened). `parse_reply` becomes
   `parse_reply_with(text, Framing::default())`.
3. `ReplyStream::with_framing(framing)` — start in `Mode::Reasoning` (and `fresh_region = true`) when
   the prompt left a block open. No speculative hold-back, nothing guessed, nothing taken back: the
   thinking text streams live on the reasoning channel.
4. Call sites: `sn-serve/src/gen.rs:467-497` — `chat_completion` holds the rendered `prompt` before it
   builds `Sse` and before both `parse_reply` calls (`gen.rs:497`, `gen.rs:529`).
5. **Delete the phantom close**: push the `CallClose` event only `if b.closed`.
6. Tests in `Engine/crates/sn-serve/tests/served_completion.rs` (no GPU; the `Scripted` engine feeds
   spans exactly as `drive()` does):
   * invert the first half of `a_thinking_turn_puts_its_reasoning_in_reasoning_content` (line 421) — it
     currently *asserts the bug* ("an unopened block is reported as content"), which is only true if one
     forgets that `render` opened the block;
   * a tool-call turn asserting `content` stays **empty** while `tool_calls` streams.
7. Gates to re-run: `cargo test -p sn-serve`, `Tools/chat-check.py`, `Tools/openai-check.py`, and
   `Tools/stream-check.py` after adding the "content stays empty during a call" assertion to its tool row.

---

## 3. 6 t/s is context depth, not this commit

`862ba34` touched `sn-core/chat.rs`, `sn-serve/gen.rs`, `sn-cli/serve.rs`, docs and tools — no kernel,
no engine. `sn run --bench N` replays the decode **graph** with no host loop at all, and it reproduces
the whole slowdown. One binary, one prompt family (`Tools/phase0_prompt.txt` repeated), prompt prefilled,
then `--bench`:

| position | ms/token (pure graph `--bench`) | t/s |
|---|---|---|
| 695 (ctx 4096, kv f16) | 45.39 | 22.0 |
| 3 479 (ctx 4096, kv f16) | 80.61 | 12.4 |
| 9 743 (ctx 16384, kv q8_0) | 171.54 | **5.83** |

End-to-end through `sn serve` (its own terminal line): 24-token prompt **26.9 t/s**, 714-token prompt
**21.6 t/s**, 3 498-token prompt **12.4 t/s**. The operator's run prefilled ~10 k tokens → 6 t/s. Every
20 t/s figure in `Docs/bench.md` (Phase 7) is `-n 128 --ctx 8192`: a large *arena* at a small
*position*, which is why no gate ever saw this.

The shape: `ms/token ≈ 35 + 14.0 µs × position`. The 35 ms floor is the weights (8.24 GB streamed at
~235 GB/s — at the card's peak, that part is fine). The per-position term is the 14 KV executions: at
57 344 B of KV per context token (`sn run` banner: "KV per token: 4096 B/execution, 57344 B/token
total"), position 9 743 reads ~558 MB per token in ~136 ms → **~4.1 GB/s effective, ~60× below the
weight-read rate of the same step**. That is the attention path, not the serving path.

Follow-up (its own phase, its own gate): profile the KV/attention executions at fixed depth
(`sn run --drop-match`, `sn gpu stages`, `Tools/ablate.py`) and make "ms/token at position N" a measured
column of `Docs/bench.md`. Recovering even half of that 4.1 GB/s is the difference between 6 t/s and
15-20 t/s on an agent-sized prompt; nothing in the serving layer can buy it back.

---

## A small real bug found while measuring (unrelated, cheap)

`nova.json`'s `run.accept = "greedy"` is read through `rv("accept")`, which `run.rs:177-179` treats as
"the flag was given", so **`sn run` fails at `draft = 0` with `--accept only means something with
--draft K`** on any machine with a generated config file: a written-out default is indistinguishable
from an explicit choice. Workaround used for the numbers above: `SN_CONFIG=/tmp/nova-bench.json` naming
only `model` and `home`. Fix shape: ask whether the key was *explicitly present* (the config layer
knows), not whether it resolves to `Some`.

## Reproduce

```bash
# symptoms 1 and 2: the channel trace of one turn (tags escaped by design), and the raw completion
./target/release/sn serve --port 8099 &              # open in ~10 s
python3 Tools/stream-trace.py http://127.0.0.1:8099 tools   # or: think — the same two requests are
./target/release/sn chat --render Tools/stream-trace-tools.json > /tmp/prompt_tools.txt  # the prompt
# symptom 3: the decode graph at depth, with no host loop in it
P=$(python3 -c "p=open('../Tools/phase0_prompt.txt').read(); import sys; sys.stdout.write(chr(10).join([p]*14))")
SN_CONFIG=/tmp/nova-bench.json ./target/release/sn run -p "$P" -n 4 --ctx 16384 --kv q8_0 --snap 1 --bench 24
```

Note the two `sn serve` caveats learned the hard way: kill it by PID (a `pkill -f` pattern matches the
shell running it), and `sn chat --render -` never sees the `-` because `main.rs` drops every `-`-prefixed
positional — pass a file path.

Still open from the previous session and untouched here: `{"temperature":0,"logprobs":true}` answers
with an empty `logprobs.content` (the chosen-token logprob exists only on the sampled program).
