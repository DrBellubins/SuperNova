# `sn serve` — the operator's contract (Phase 10.3 / 10.5)

One loaded GGUF, one port, OpenAI-shaped. The contract is `llama-server`'s, not a re-reading of it:
field names, aliases, error `type` strings and the `timings` object are what the reference sends,
because clients branch on those.

```
sn serve <model.gguf> [--alias NAME] [--host 127.0.0.1] [--port 8080]
                      [--ctx 4096] [--chunk 512] [--kv f16|q8_0|q4_0]
                      [--parallel N] [--snap N] [--draft K]
                      [--api-key k1,k2] [--cors 1]
```

Every flag below also has a `nova.json` key (`docs/config.md`), which is what makes "the same server
twice" a file rather than a shell history: a flag still wins over the file, and the file only says
what the flag would have defaulted to. `sn config show` prints which of the two answered.

| flag | meaning |
|---|---|
| `--alias` | the `id` every response reports. Defaults to the file's basename. Any `model` in a request is accepted (single-model mode is lenient, as llama.cpp's is). |
| `--ctx` | positions per session. A prompt that leaves no room to predict is a `400 exceed_context_size_error`, never a truncation. |
| `--parallel N` | the captured `n_seq` capacity, i.e. how many sessions have a cache of their own. Each session multiplies the state line (92 MB/token-window for this checkpoint) — and because `Engine::open` reserves every sequence's regions up front, an `N` that does not fit fails **at startup**, not on the request that needed it. |
| `--snap N` | GDN snapshot slots per sequence. Sessions need one beyond the speculative ones: `N >= n_draft + 1`, checked when the engine opens. |
| `--api-key` | comma-separated. `Authorization: Bearer <k>` or `X-Api-Key: <k>`; `/health` is exempt so a load balancer can poll without a credential. |
| `--cors 1` | send the CORS headers and answer `OPTIONS`. Off by default: a server on a shared host that answers `*` hands the machine to whatever page the operator has open. |
| `--chunk`, `--kv`, `--draft` | as in `sn run` — see `Docs/bench.md`. |

There is no TLS and no HTTP/2: put a proxy in front if you want either. The accept loop is
**sequential** on purpose — one model and one set of captured graphs serialise requests anyway — so
`--parallel` is a capacity for distinct sessions, not a thread pool: two concurrent requests mean one
runs and one waits.

## Routes

| route | |
|---|---|
| `GET /health` | the literal `OK` (a health check reads the body, not just the status) |
| `GET /v1/models`, `/models` | exactly one entry: the alias, plus `meta` read from the GGUF |
| `GET /props` | `eos`, `n_ctx`, `n_ctx_train`, `add_bos_token`, `total_slots`, `llama_chat_apply_template: "internal"`, `chat_template_caps` |
| `POST /tokenize`, `/detokenize` | pi's provider's bookkeeping; `inverse`, `no_special`, `with_pieces` |
| `POST /apply-template` | the checkpoint's ChatML framing, no generation — 10.2's debug surface |
| `POST /v1/chat/completions/input_tokens`, `/v1/responses/input_tokens` | token count over the same rendering, no generation |
| `POST /v1/chat/completions` | the main route, streaming and not |
| `POST /v1/completions` | OpenAI's text route (`prompt` as string, `[string]`, `[ids]`, `[[ids]]`) |
| `POST /completion`, `/completions` | llama.cpp-native: adds `content` alongside `text`, and `completion_probabilities` when `n_probs` is asked for. **This is the route pi's classifier uses** (`n_probs` with `temperature: 0`, no logits read-back). |
| `POST /state/save`, `/state/load` | one session's KV + GDN + ids, to and from a file (see below) |
| `OPTIONS *` | 204 with the CORS headers, when `--cors` |

Anything else is `404 not_found_error`. Explicitly **not implemented**, each answered
`501 not_supported_error` rather than silently ignored, so the answer is discoverable: `/slots*`,
`/lora-adapters`, the web UI and its assets, `/v1/embeddings` (this checkpoint has no pooling head),
`/v1/audio/speech`, `/v1/realtime`, `/v1/messages` (Anthropic), `/v1/responses` streaming, MCP,
multi-model routing, HF download, `logit_bias` (it wants the whole logits row on the host, which
every other route avoids on purpose), `mirostat*`, LoRA, `suffix`, `echo`, and `n != 1`.

## Request fields

Accepted, with llama.cpp's aliases: `messages` (string or `[{type:"text",text}]` content, assistant
`tool_calls`, `tool` with `tool_call_id`), `model`, `max_tokens` / `max_completion_tokens` /
`n_predict`, `stop` (string or array), `temperature` / `temp`, `top_p`, `top_k`, `min_p`,
`typical_p`, `frequency_penalty` / `penalty_freq`, `presence_penalty` / `penalty_present`,
`repeat_penalty` / `penalty_repeat`, `repeat_last_n` / `penalty_last_n`, `seed`, `logprobs`,
`top_logprobs` / `n_probs` (≤ 20), `response_format` / `json_schema` (both the flat and the wrapped
`{"json_schema":{…}}` spelling), `grammar` (only inside the GBNF subset `sn-core::grammar` parses),
`tools` / `tool_choice` / `parallel_tool_calls`, `chat_template_kwargs` (and `enable_thinking` at top
level), `reasoning_format`, `stream`, `stream_options.include_usage`, `eos`, `ignore_eos`,
`cache_prompt`, `n_keep`, `cache_prompt`, `user` / `prompt_cache_key` / `session_id` (see sessions),
plus `x-supernova-session` as a header. Unknown fields are **ignored** — rejecting them is what
breaks clients. A bad value in a *known* field is a 400 that names the field.

## Response

`{id, object, created, model, system_fingerprint, choices:[{index, message, logprobs, finish_reason}],
usage, timings}`, where `timings` keeps llama.cpp's names (`cache_n`, `prompt_n`, `prompt_ms`,
`prompt_per_token_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
`predicted_per_token_ms`, `predicted_per_second`) because clients read them by name to show context
pressure. `finish_reason` is `stop` (end-of-turn id or a stop string), `length` (budget or a full
window) or `tool_calls`; never `content_filter`, never `function_call`. A turn that ends in calls
reports `content: null` and `tool_calls: [{id, type:"function", function:{name, arguments}}]` with
`arguments` as JSON text — converted back from the Python the template renders.

Streaming is SSE with `Transfer-Encoding: chunked`: role chunk → `reasoning_content` deltas (while
inside the thinking block) → `content` deltas → one `tool_calls` delta per call → a chunk with
`delta: {}` and the `finish_reason` → a `choices: []` + `usage` chunk **only** when
`stream_options.include_usage` → `data: [DONE]`. Every chunk carries the same `id`/`created`/`model`.
Deltas are produced by re-parsing the completion so far and sending only what has not been sent, with
a tail held back while it could still become a template marker — so a half-seen marker never renders
as the start of an answer, and nothing is ever re-sent.

Errors use `{"error":{"message","type","param","code"}}` with the reference's types:
`invalid_request_error` 400, `exceed_context_size_error` 400, `authentication_error` 401,
`permission_error` 403, `not_found_error` 404, `server_error` 500, `not_supported_error` 501,
`unavailable_error` 503.

## Sessions and prefix reuse

A request that names a session (`session_id`, `prompt_cache_key`, `user`, `safety_identifier`, or the
`x-supernova-session` header) keeps a cache slot; the next request with the same key runs on it. A
request that names none still gets reuse when it can: the slot whose transcript already matches the
most of the prompt wins, if that match is ≥ 8 tokens (one shared framing token is noise).

Reuse is only ever at a **snapshot boundary**. The model is hybrid: the KV rows are half the state,
because 42 gated-DeltaNet recurrences each carry everything they have read in one live matrix, so a
KV prefix without the recurrent state at the same length is not a prefix, it is a wrong answer. At the
end of every request the sequence's GDN state is copied into its session snapshot slot (92 MB, two
kernel launches) and the KV length that pairs with it is recorded; the next request rewinds to that
boundary and prefills only the tokens after it. A request that diverges *before* the boundary
re-prefills everything — the honest slow path, never a partial state.

What the engine skipped is reported as `usage.prompt_tokens_details.cached_tokens` and
`timings.cache_n`, in every response, so reuse is visible rather than implied. A cancelled or
disconnected request leaves its session reusable: the transcript and the snapshot are written from the
ids actually accepted, and nothing else is held.

## `/state/save` and `/state/load`

```json
{"path": "/tmp/sess.json", "session_id": "chat-1"}
```

One file per session: a header (model identity hash, `n_ctx`, `n_seq`, KV type, per-execution counts,
the cache lengths) then the KV rows actually filled, the 42 GDN states and conv windows, and the
token ids the cache was built from. The ids are part of the file because a loaded cache the session
cannot describe is a cache it will never reuse — and re-prefilling 32 k tokens to discover that is
exactly the cost `/state` exists to avoid.

A file whose header disagrees with this server — different checkpoint, different `n_ctx`, different
KV type, different plan — is a `400`, never a wrong answer. `model_hash` is FNV-1a over path, file
size, tensor count, architecture, vocab and trained context.

## Known gaps (measured, not smoothed over)

* **Schema grammars.** `response_format: {type:"json_schema"}` compiles a grammar whose repeated
  property pair (`( ws "," ws pair )*`) loses a key after the second occurrence — see the ignored
  `a_schema_compiles_to_a_grammar_that_tracks_the_schema` in `sn-core/src/grammar.rs`. Plain
  `json_object` (the built-in JSON grammar) is sound; the schema path is not yet.
* **Grammar cost is host work per token, and the engine now quits rather than burning a machine.**
  Most grammars are cheap (~8 ms/token against ~114 ms/token of decode), but the mask is host work over
  248 320 candidates every step. The engine stops a constrained request once cumulative mask work
  passes `MASK_BUDGET_MS` (4 s), naming the measured cost; the server additionally prices the first mask
  and answers `501` above 250 ms/token.
* **Constrained requests break the "one launch, zero syncs" rule** by design: each step uploads a
  31 KB mask. Unconstrained requests keep the invariant exactly as Phases 7–9 measured it.
* **A schema grammar can wedge the server, and neither guard catches it.** The first `mask()` of a
  grammar compiled from a JSON schema does not return: the cost sits inside a *single* derivative, not
  spread across steps, so both guards miss it — the server's probe (which masks once to price a
  request) hangs on that same call, and the engine's cumulative `MASK_BUDGET_MS` is only checked
  *between* steps. Because the accept loop is sequential, the server then stops answering anyone, and
  `Tools/openai-check.py`'s `response_format` row reports a client-side timeout instead of a verdict.
  The fix is a mask that can be abandoned — a state-count or wall-clock bound inside
  `sn_core::grammar`'s derivative walk, so that a mask returns an error rather than never — not a
  bigger probe. Related: the ignored `a_schema_compiles_to_a_grammar_that_tracks_the_schema`.
* **Sessions reuse at the conversation boundary, not the end of a turn.** A follow-up turn shares the
  conversation up to the previous prompt's last token *minus the generation opener*: the opener that
  invites this answer sits in the middle of the next turn's prompt, so a snapshot taken at the end of
  a prompt is at a length the next request does not begin with. `conversation_len` (rendered by
  `sn_core::chat::render_conversation`) is the boundary `reuse_prefix_conversation` pauses at and
  snapshots, and it is what makes `cached_tokens` non-zero on turn two. GDN is why the pause matters: a
  recurrence cannot be rewound to a length it never reached.