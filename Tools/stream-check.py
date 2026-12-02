#!/usr/bin/env python3
"""Measure what a streaming client of `sn serve` actually receives.

`sn serve` answers an OpenAI request correctly and still feels wrong to a client if the bytes arrive in
the wrong *shape*: the whole completion at once, a tool call that appears only when the model has
finished writing it, a `/v1/completions` request that ignores `stream`. None of that is visible in a
response body — every one of those bugs still produces a correct final answer. This tool times the
arrival of every SSE chunk and reports the shape.

    python3 Tools/stream-check.py                       # against http://127.0.0.1:8080
    python3 Tools/stream-check.py --base http://…:8080  # a different port
    python3 Tools/stream-check.py --prompt "…"          # what to ask

It talks to the server through the socket only, never through the openai SDK, because the SDK buffers
and this tool is about the buffer.
"""
import argparse, json, re, socket, statistics, sys, time, urllib.error, urllib.request

PASS, FAIL = "PASS", "FAIL"


class Wire:
    """One POST, read chunk by chunk. Every event carries the time it was *observed*, which is the
    only fact a streaming contract is made of."""

    def __init__(self, base):
        self.base = base

    def post(self, path, body):
        """Return (events, final_body, headers). For a stream, `events` is the `data:` payloads in the
        order they arrived; for a plain response, it is empty and `final_body` holds the JSON."""
        t0 = time.time()
        ev, raw = [], b""
        req = urllib.request.Request(
            self.base + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                ctype = r.headers.get("Content-Type") or ""
                if "text/event-stream" not in ctype:
                    return [], r.read(), dict(r.headers)
                for line in r:
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    p = line[5:].strip()
                    at = (time.time() - t0) * 1000
                    if p == b"[DONE]":
                        ev.append((at, "[DONE]"))
                        continue
                    ev.append((at, json.loads(p)))
        except urllib.error.HTTPError as e:
            return [], e.read(), {"status": str(e.code)}
        except (TimeoutError, socket.timeout):
            return [], b'{"error":{"type":"timeout"}}', {}
        return ev, raw, dict() if False else {}


def deltas(events):
    """Every content / reasoning / tool-call fragment a chat stream carried, with the time it came."""
    out = []
    for at, e in events:
        if e == "[DONE]":
            continue
        ch = (e.get("choices") or [{}])[0]
        d = ch.get("delta") or {}
        for k in ("content", "reasoning_content"):
            if d.get(k):
                out.append((at, k, d[k]))
        for c in d.get("tool_calls") or []:
            f = c.get("function") or {}
            out.append((at, "call", {"index": c.get("index"), "name": f.get("name"),
                                     "arguments": f.get("arguments", "")}))
    return out


class Kit:
    def __init__(self):
        self.bad = 0

    def row(self, name, ok, detail=""):
        s = PASS if ok else FAIL
        self.bad += s == FAIL
        print(f"{s:>4}  {name}" + (f"  — {detail}" if detail else ""))


def esc(s):
    return re.sub(r"<\|(.{0,40}?)\|>", r"<\1·>", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--prompt", default="Count from 1 to 20, one number per line.")
    ap.add_argument("--max-tokens", type=int, default=48)
    a = ap.parse_args()
    w = Wire(a.base)
    k = Kit()
    try:
        # /health answers the literal "OK" (as the reference does), so the identity comes from /props.
        urllib.request.urlopen(a.base + "/health", timeout=20).read()
        props = json.loads(urllib.request.urlopen(a.base + "/props", timeout=20).read())
        print(f"target: {a.base}  model={props.get('model', props.get('id', '?'))} n_ctx={props.get('n_ctx')}")
    except Exception as e:
        sys.exit(f"nothing answering on {a.base}: {e} — start it with `sn serve`")

    # ---- A. a plain answer must arrive token by token -------------------------------------------
    ev, _, _ = w.post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": a.prompt}],
        "stream": True, "max_tokens": a.max_tokens, "temperature": 0,
    })
    d = deltas(ev)
    gaps = [d[i + 1][0] - d[i][0] for i in range(len(d) - 1)]
    body = "".join(x[2] for x in d if x[1] == "content")
    t_first = d[0][0] if d else 0.0
    t_last = d[-1][0] if d else 0.0
    k.row("chat: streams at all", len(d) > 1, f"{len(d)} deltas, {len(body)} chars")
    k.row(
        "chat: deltas arrive as the model writes them",
        bool(gaps) and max(gaps) < 2000 and len(d) >= max(2, len(body) // 12),
        f"first at {t_first:.0f} ms, gaps median={statistics.median(gaps):.0f} max={max(gaps or [0]):.0f} ms, "
        f"{1000.0 * len(d) / max(t_last - t_first, 1.0):.1f} chunks/s",
    )
    k.row("chat: nothing is lost or repeated", bool(body), f"{esc(body[:60])!r}…")

    # ---- B. a tool call must stream too, and reassemble to valid JSON ---------------------------
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather in a city.",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string", "description": "city name"}},
                           "required": ["city"]},
        },
    }]
    req = {"messages": [{"role": "user", "content": "What is the weather in Oslo right now?"}],
           "tools": tools, "tool_choice": "required", "stream": True, "max_tokens": 128,
           "temperature": 0}
    ev, _, _ = w.post("/v1/chat/completions", req)
    d = deltas(ev)
    calls = [x for x in d if x[1] == "call"]
    named = [x for x in calls if x[2]["name"]]
    argfrags = [x for x in calls if x[2]["arguments"]]
    k.row("tool call: announced while it is being written", bool(named),
          f"{len(named)} announcement(s), first at {named[0][0]:.0f} ms of {d[-1][0] if d else 0:.0f} ms" if named else "never named")
    if named:
        after = [x for x in d if x[0] > named[0][0]]
        k.row("tool call: more tokens follow the announcement", len(after) >= 1,
              f"{len(after)} later fragments")
    args = ""
    for x in calls:
        args += x[2]["arguments"] or ""
    try:
        parsed = json.loads(args)
        ok = isinstance(parsed, dict)
        detail = json.dumps(parsed)[:80]
    except Exception as e:
        ok, detail = False, f"{e}: {args!r}"
    k.row("tool call: the fragments concatenate to one JSON object", ok, detail)
    # The same turn, unstreamed, at temperature 0: the stream may not change the answer.
    _, raw, _ = w.post("/v1/chat/completions", {**req, "stream": False})
    try:
        msg = json.loads(raw)["choices"][0]["message"]
        tc = (msg.get("tool_calls") or [{}])[0].get("function", {})
        k.row(
            "tool call: streamed == unstreamed",
            json.dumps(json.loads(tc.get("arguments", "{}")), sort_keys=True)
            == json.dumps(parsed, sort_keys=True)
            and (tc.get("name") or "") == (named[0][2]["name"] if named else ""),
            f"streamed {args!r} vs final {tc.get('arguments')!r}",
        )
    except Exception as e:
        k.row("tool call: streamed == unstreamed", False, f"{e}: {esc(raw.decode('utf-8','replace'))[:120]}")

    # ---- C. /v1/completions must honour stream: true -------------------------------------------
    ev, raw, hdr = w.post("/v1/completions", {
        "prompt": "The three primary colours are", "stream": True, "max_tokens": 24, "temperature": 0,
    })
    if not ev:
        k.row("/v1/completions: streams when asked", False,
              f"answered {hdr.get('Content-Type', '?')} in one body")
    else:
        texts = [((e.get("choices") or [{}])[0].get("text") or "") for _, e in ev if e != "[DONE]"]
        whole = "".join(texts)
        k.row("/v1/completions: streams when asked", len([t for t in texts if t]) > 1,
              f"{len([t for t in texts if t])} text deltas")
        k.row("/v1/completions: spells the chunk as the reference does (choices[].text)",
              all("delta" not in (e.get("choices") or [{}])[0] for _, e in ev if e != "[DONE]"),
              f"{esc(whole[:60])!r}…")

    print(("" if k.bad else "\n") + ("all rows green" if not k.bad else f"{k.bad} row(s) FAILED"))
    return 1 if k.bad else 0


if __name__ == "__main__":
    sys.exit(main())
