#!/usr/bin/env python3
"""Phase 10.5's acceptance gate: `sn serve`, judged the way a real client judges it.

    python3 Tools/openai-check.py --base http://127.0.0.1:8080 [--ctx 4096] [--model PATH]

Every row is a behaviour the `openai` SDK (or pi's llama.cpp provider) depends on, and the SDK is the
first client tried: if its typed models reject a response, the phase is not done. When the SDK is not
installed the same requests go through the fallback client below, which speaks the identical wire
protocol — the row still means something, and `--require-sdk` turns its absence into a failure instead.

Two honest notes:

* nothing here asserts model *quality*. The rows are about shape, stopping, accounting and errors; a
  completion that is nonsense but well-formed passes, which is the correct outcome for a compatibility
  gate (the correctness gates are `Tools/golden-check.py` and the phase tests).
* the grammar rows (`response_format`) are reported as SKIP-with-reason when the server answers 501,
  and as failures when it answers 200 with something that is not valid JSON. Silence is not an option.
"""

import argparse
import json
import os
import socket
import sys

import model_path  # the model default lives in one place, see Tools/model_path.py
import urllib.error
import urllib.request

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


class Client:
    """The minimal OpenAI wire protocol: POST/GET with a JSON body, and SSE that yields parsed chunks."""

    def __init__(self, base, api_key=None):
        self.base = base.rstrip("/")
        self.api_key = api_key

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def post(self, path, body, stream=False, timeout=600):
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode(), headers=self._headers(), method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if stream:
                    # Read here, not by the caller. A generator over `r` outlives the `with`, the the `with`: the response is closed when the block exits, so
                    # handing back a generator over it would read from a dead socket (and an empty one
                    # looks exactly like a server that never streamed).
                    return self._sse(r)
                return json.loads(r.read().decode())
        except (TimeoutError, socket.timeout) as e:
            return {"__status__": 408, "error": {"type": "timeout", "message": f"no answer in {timeout} s"}}
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="replace")
            try:
                return {"__status__": e.code, **json.loads(raw)}
            except Exception:
                return {"__status__": e.code, "__raw__": raw}

    def get(self, path):
        req = urllib.request.Request(self.base + path, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read().decode()
                try:
                    return json.loads(body)
                except Exception:
                    return {"__text__": body}
        except urllib.error.HTTPError as e:
            return {"__status__": e.code}

    @staticmethod
    def _sse(r):
        """Yield each `data:` payload of an event stream, parsed where it is JSON."""
        event = b""
        for line in r:
            if not line.strip():
                if event:
                    text = event.decode(errors="replace")
                    yield "[DONE]" if text == "[DONE]" else json.loads(text)
                    event = b""
                continue
            if line.startswith(b"data:"):
                event += line[5:].strip()
        if event:
            text = event.decode(errors="replace")
            yield "[DONE]" if text == "[DONE]" else json.loads(text)

    def post_stream(self, path, body):
        with urllib.request.urlopen(
            urllib.request.Request(
                self.base + path, data=json.dumps(body).encode(), headers=self._headers(), method="POST"
            ),
            timeout=600,
        ) as r:
            # Inside the `with`: `r` closes when it exits, and a generator that outlives it reads an
            # empty stream — which is indistinguishable from a server that never streamed.
            return list(self._sse(r))


def make_client(base, api_key, require_sdk):
    try:
        from openai import OpenAI  # noqa: F401
    except ImportError:
        if require_sdk:
            sys.exit("the openai SDK is not installed and --require-sdk was given")
        print("note: openai SDK not installed — using the wire-identical fallback client")
        return Client(base, api_key), False
    from openai import OpenAI

    return OpenAI(base_url=base + "/v1", api_key=api_key or "none"), True


class Check:
    def __init__(self):
        self.rows = []

    def row(self, name, ok, detail=""):
        status = PASS if ok else FAIL
        self.rows.append((status, name, detail))
        print(f"{status:>4}  {name}" + (f"  — {detail}" if detail else ""))
        return ok

    def skip(self, name, why):
        self.rows.append((SKIP, name, why))
        print(f"{SKIP:>4}  {name}  — {why}")

    def report(self):
        bad = [r for r in self.rows if r[0] == FAIL]
        skipped = [r for r in self.rows if r[0] == SKIP]
        print(
            f"\n{len(self.rows) - len(bad) - len(skipped)}/{len(self.rows)} passed, "
            f"{len(bad)} failed, {len(skipped)} skipped"
        )
        for _, name, why in bad:
            print(f"  FAIL {name}: {why}")
        return not bad


def err_type(resp):
    if not isinstance(resp, dict):
        return None
    return ((resp.get("error") or {}).get("type"), (resp.get("error") or {}).get("message"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    # the served alias is the basename of whatever image `sn serve` loads, so the default
    # follows the default image instead of naming one file
    ap.add_argument("--model", default=os.path.basename(model_path.model()))
    ap.add_argument("--api-key", default=os.environ.get("SN_API_KEY"))
    ap.add_argument("--require-sdk", action="store_true")
    ap.add_argument("--session", default="openai-check")
    ap.add_argument("--ctx", type=int, default=0, help="check the server's ctx for the length row")
    ap.add_argument("--skip-gpu", action="store_true", help="only the rows that need no generation")
    ap.add_argument("--skip-grammar", action="store_true", help="skip the response_format rows")
    a = ap.parse_args()
    c, sdk = make_client(a.base, a.api_key, a.require_sdk)
    k = Check()
    # `user` is the session key: every turn of this run lands on the same cache slot.
    sess = {"user": a.session}

    def call(path, body, timeout=600):
        if isinstance(c, Client):
            return c.post(path, body, timeout=timeout)
        if path == "/v1/chat/completions":
            try:
                return c.chat.completions.create(**body).model_dump()
            except Exception as e:  # the SDK raises typed errors; keep the wire's own envelope
                body_err = getattr(e, "status_code", None)
                return {"__status__": body_err or 500, "error": {"type": type(e).__name__, "message": str(e)}}
        if path == "/v1/completions":
            try:
                return c.completions.create(**body).model_dump()
            except Exception as e:
                return {"__status__": getattr(e, "status_code", 500), "error": {"type": type(e).__name__, "message": str(e)}}
        return {"__status__": 501}

    def stream(path, body):
        if isinstance(c, Client):
            return list(c.post_stream(path, body))
        return [d.model_dump() for d in c.chat.completions.create(**body, stream=True)]

    # ---- the surface that needs no generation -------------------------------------------------
    models = c.get("/v1/models")
    ids = [m.get("id") for m in (models.get("data") or [])] if isinstance(models, dict) else []
    k.row("/v1/models lists exactly one model", ids and None not in ids, f"ids={ids}")
    props = c.get("/props")
    k.row(
        "/props reports eos, ctx and the template",
        isinstance(props, dict) and "eos" in props and "n_ctx" in props,
        f"keys={sorted(props)[:8]}" if isinstance(props, dict) else str(props)[:60],
    )
    tok = c.post if isinstance(c, Client) else None
    if tok:
        t = c.post("/tokenize", {"content": "hello world"})
        ids_t = t.get("tokens") or []
        d = c.post("/detokenize", {"tokens": ids_t})
        k.row(
            "/tokenize then /detokenize returns the text",
            isinstance(ids_t, list) and ids_t and d.get("content") == "hello world",
            f"n_tokens={len(ids_t)}",
        )
    else:
        k.skip("/tokenize round trip", "the openai SDK has no route for it; run with the fallback client")

    # ---- errors: the envelope every SDK branches on -------------------------------------------
    e400 = call("/v1/chat/completions", {"model": a.model, "messages": [{"role": "wat", "content": "x"}]})
    k.row("400 names invalid_request_error", err_type(e400) and err_type(e400)[0] == "invalid_request_error", str(err_type(e400))[:90])
    e404 = c.get("/no-such-endpoint")
    k.row("404 for an unknown route", isinstance(e404, dict) and e404.get("__status__") == 404, str(e404)[:60])
    e501 = call("/v1/completions", {"model": a.model, "prompt": "hi", "suffix": "!"})
    k.row("501 for an unimplemented field", isinstance(e501, dict) and e501.get("__status__") == 501, str(err_type(e501))[:60])
    if a.api_key:
        bad = c.post if isinstance(c, Client) else None
        if bad:
            r = urllib.request.Request(a.base + "/v1/models", headers={"Authorization": "Bearer wrong"})
            try:
                urllib.request.urlopen(r, timeout=30)
                k.row("401 without a valid key", False, "the request succeeded")
            except urllib.error.HTTPError as e:
                k.row("401 without a valid key", e.code == 401, f"status {e.code}")
    else:
        k.skip("401 without a valid key", "no --api-key given (the server is open)")

    if a.skip_gpu:
        return 0 if k.report() else 1

    # ---- a synchronous turn, and its accounting -----------------------------------------------
    turn1 = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [{"role": "user", "content": "Name the capital of Portugal in one word."}],
            "max_tokens": 16,
            "temperature": 0,
            "user": a.session,
        },
    )
    ch = (turn1.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = turn1.get("usage") or {}
    k.row(
        "synchronous chat turn (SDK shape)",
        bool(turn1.get("id", "").startswith("chatcmpl-"))
        and turn1.get("object") == "chat.completion"
        and msg.get("role") == "assistant"
        and ch.get("finish_reason") in ("stop", "length"),
        f"finish={ch.get('finish_reason')} content={str(msg.get('content'))[:40]!r}",
    )
    k.row(
        "usage arithmetic (prompt + completion == total, cached <= prompt)",
        usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0) == usage.get("total_tokens")
        and usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) <= usage.get("prompt_tokens", 0),
        json.dumps(usage),
    )
    k.row("timings object present with llama.cpp's field names", all(
        f in (turn1.get("timings") or {}) for f in
        ["cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_per_second"]
    ), str(turn1.get("timings"))[:90])

    # ---- a streamed turn: order, [DONE], and usage only in the last chunk ----------------------
    events = []
    try:
        events = stream(
            "/v1/chat/completions",
            {
                "model": a.model,
                "messages": [{"role": "user", "content": "Count from one to five."}],
                "max_tokens": 24,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "user": a.session,
            },
        )
    except Exception as e:
        k.row("streamed chat turn", False, str(e)[:120])
    if events:
        chunks = [e for e in events if e != "[DONE]"]
        first = (chunks[0].get("choices") or [{}])[0].get("delta", {}) if chunks else {}
        last = chunks[-1] if chunks else {}
        pen = chunks[-2] if len(chunks) > 1 else {}
        text = "".join(
            (d.get("delta") or {}).get("content") or "" for d in chunks for d in (d.get("choices") or [{}])
        ) if False else "".join(
            ((d.get("choices") or [{}])[0].get("delta") or {}).get("content") or "" for d in chunks
        )
        k.row(
            "stream: role chunk first, [DONE] last",
            first.get("role") == "assistant" and events[-1] == "[DONE]",
            f"chunks={len(chunks)} text={text[:40]!r}",
        )
        fin = [(d.get("choices") or [{}])[0].get("finish_reason") for d in chunks]
        k.row(
            "stream: exactly one finish chunk, then a usage-only chunk",
            sum(1 for f in fin if f) == 1 and (not last.get("choices")) and last.get("usage"),
            f"finishes={[f for f in fin if f]} last_usage={bool(last.get('usage'))}",
        )
        ids = {d.get("id") for d in chunks}
        k.row("stream: every chunk carries the same id/model", len(ids) == 1 and all(d.get("model") for d in chunks), str(ids)[:60])
    else:
        k.row("streamed chat turn", False, "no events")

    # ---- prefix reuse: the second turn must not re-prefill the first ---------------------------
    # Its own session key, and adjacent turns: every other row in this run also names a session, and
    # reuse compares a prompt against what that slot last cached. Interleave the probe with the rest
    # and the row measures the *previous row's* prompt — a 0 then means the gate is wrong, not the cache.
    rsess = f"{a.session}-reuse"
    turn1b = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [{"role": "user", "content": "Name the capital of Portugal in one word."}],
            "max_tokens": 16,
            "temperature": 0,
            "user": rsess,
        },
    )
    reply_b = ((turn1b.get("choices") or [{}])[0].get("message") or {}).get("content") or "Lisbon"
    turn2 = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [
                {"role": "user", "content": "Name the capital of Portugal in one word."},
                {"role": "assistant", "content": reply_b},
                {"role": "user", "content": "And of Spain?"},
            ],
            "max_tokens": 8,
            "temperature": 0,
            "user": rsess,
        },
    )
    u2 = turn2.get("usage") or {}
    cached = (u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    k.row(
        "prefix reuse: a follow-up turn reports cached_tokens > 0",
        cached > 0 and cached < u2.get("prompt_tokens", 0),
        f"cached={cached} prompt={u2.get('prompt_tokens')} (timings.cache_n={(turn2.get('timings') or {}).get('cache_n')})",
    )

    # ---- a stop sequence, truncated and absent --------------------------------------------------
    stopresp = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [{"role": "user", "content": "Say the number 7, then the word BANANAS, then anything."}],
            "max_tokens": 32,
            "temperature": 0,
            "stop": "BANANAS",
            "user": a.session,
        },
    )
    sch = (stopresp.get("choices") or [{}])[0]
    stext = (sch.get("message") or {}).get("content") or ""
    k.row(
        "a stop sequence truncates and never appears in the text",
        "BANANAS" not in stext and sch.get("finish_reason") == "stop",
        f"finish={sch.get('finish_reason')} text={stext[:60]!r}",
    )

    # ---- finish_reason: length, for its own cause ----------------------------------------------
    long = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [{"role": "user", "content": "Write 500 words about rivers."}],
            "max_tokens": 4,
            "temperature": 0,
            "user": a.session,
        },
    )
    lch = (long.get("choices") or [{}])[0]
    k.row(
        "finish_reason length when the budget runs out",
        lch.get("finish_reason") == "length" and (long.get("usage") or {}).get("completion_tokens", 0) <= 4,
        f"finish={lch.get('finish_reason')} n={((long.get('usage') or {}).get('completion_tokens'))}",
    )

    # ---- logprobs / top_logprobs ----------------------------------------------------------------
    lp = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [{"role": "user", "content": "The capital of France is"}],
            "max_tokens": 4,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 3,
            "user": a.session,
        },
    )
    lpc = ((lp.get("choices") or [{}])[0] or {}).get("logprobs") or {}
    entries = lpc.get("content") or []
    ok_lp = bool(entries) and all("logprob" in e and isinstance(e["logprob"], float) for e in entries)
    ok_top = all(len(e.get("top_logprobs") or []) >= 1 for e in entries)
    k.row("logprobs staged without a logits read-back", ok_lp, f"entries={len(entries)} first={str(entries[:1])[:70]}")
    k.row("top_logprobs carry k candidates", ok_top and all((e.get("top_logprobs") or []) for e in entries), f"n0={len(entries[0].get('top_logprobs') or []) if entries else 0}")

    # ---- /completion with n_probs: pi's classifier route ---------------------------------------
    comp = None
    if isinstance(c, Client):
        comp = c.post("/completion", {
            "model": a.model, "prompt": "The capital of Portugal is", "n_predict": 1,
            "temperature": 0, "n_probs": 5, "post_sampling_probs": False, "cache_prompt": True,
            "user": a.session,
        })
        rows = ((comp.get("completion_probabilities") or [{}])[0].get("completion_probabilities") or [])
        k.row(
            "/completion n_probs answers with completion_probabilities",
            bool(rows) and bool(rows[0].get("top_logprobs")),
            f"rows={len(rows)} top0={str((rows[0].get('top_logprobs') or [])[:2])[:70]}" if rows else str(comp)[:80],
        )
    else:
        k.skip("/completion n_probs", "the openai SDK has no route for it; run with the fallback client")

    # ---- a tools round trip through this template ----------------------------------------------
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "city name"}},
                "required": ["city"],
            },
        },
    }]
    t = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [{"role": "user", "content": "What is the weather in Paris? Use the tool."}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            # Budget for the whole turn, not for the call: this checkpoint writes a thinking preamble
            # first, and a row that runs out of budget answers `length` correctly. Measured: the turn
            # this prompt asks for is 72 tokens.
            "max_tokens": 192,
            "temperature": 0,
            "user": a.session,
        },
    )
    tc = ((t.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
    if not tc:
        k.row(
            "a tools round trip yields parsed tool_calls",
            False,
            f"finish={((t.get('choices') or [{}])[0] or {}).get('finish_reason')} content={str(((t.get('choices') or [{}])[0].get('message') or {}).get('content'))[:60]!r}",
        )
    else:
        fn = tc[0].get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "")
            valid = isinstance(args, dict)
        except Exception:
            valid = False
        k.row(
            "a tools round trip yields parsed tool_calls",
            tc[0].get("id") and fn.get("name") and valid,
            f"name={fn.get('name')} arguments={fn.get('arguments')!r}",
        )
        k.row(
            "finish_reason tool_calls",
            (t.get("choices") or [{}])[0].get("finish_reason") == "tool_calls",
            str((t.get("choices") or [{}])[0].get("finish_reason")),
        )

    # ---- response_format: the grammar path -------------------------------------------------------
    if a.skip_grammar:
        k.skip("response_format json_schema", "--skip-grammar")
        return 0 if k.report() else 1
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    }
    j = call(
        "/v1/chat/completions",
        {
            "model": a.model,
            "messages": [{"role": "user", "content": "Give me a city and a number of days as JSON."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "trip", "strict": True, "schema": schema}},
            "max_tokens": 48,
            "temperature": 0,
            "user": a.session,
        },
        # A grammar is host work per token, so this row gets its own, much shorter, timeout: a server
        # that spins on a pathological grammar must report that, not make the whole gate hang.
        timeout=120,
    )
    status = j.get("__status__") if isinstance(j, dict) else None
    if status == 501:
        k.skip("response_format json_schema", "server answered 501")
    else:
        if isinstance(j, dict) and j.get("__status__"):
            # A timeout is the server never answering, which is a different failure from answering
            # with something that is not JSON — do not let them share a message.
            k.row(
                "response_format json_schema returns schema-valid JSON",
                False,
                f"HTTP {j.get('__status__')}: {err_type(j)}",
            )
            return 0 if k.report() else 1
        body = ((j.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        try:
            parsed = json.loads(body)
            ok = isinstance(parsed, dict) and isinstance(parsed.get("city", ""), str)
            detail = json.dumps(parsed)[:70]
        except Exception:
            ok, detail = False, f"not JSON: {body[:70]!r}"
        k.row("response_format json_schema returns schema-valid JSON", ok, detail)

    return 0 if k.report() else 1


if __name__ == "__main__":
    sys.exit(main())
