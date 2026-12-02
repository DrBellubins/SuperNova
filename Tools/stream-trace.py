#!/usr/bin/env python3
"""Dump every SSE delta of one chat turn: time, channel, escaped text."""
import json, re, sys, time, urllib.request

BASE = sys.argv[1]
MODE = sys.argv[2]  # "think" or "tools"
Q = ("A farmer has 17 sheep and all but 9 die. How many are left? Answer with a number and one short sentence."
     if MODE == "think" else "What is the weather in Oslo right now?")
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "city name"}},
                         "required": ["city"]}}}]

body = {"messages": [{"role": "user", "content": Q}], "stream": True, "max_tokens": 128, "temperature": 0}
if MODE == "tools":
    body["tools"] = TOOLS
    body["tool_choice"] = "required"


def esc(s):
    return re.sub(r"<(.{0,30}?)>", r"[<\1|]", s)


req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"}, method="POST")
t0 = time.time()
with urllib.request.urlopen(req, timeout=900) as r:
    for line in r:
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        p = line[5:].strip()
        if p == b"[DONE]":
            print(f"{(time.time()-t0)*1000:7.0f}  [DONE]")
            break
        e = json.loads(p)
        ch = (e.get("choices") or [{}])[0]
        d = ch.get("delta") or {}
        for k in ("reasoning_content", "content"):
            if d.get(k):
                print(f"{(time.time()-t0)*1000:7.0f}  {k:17s} {esc(d[k])!r}")
        for c in d.get("tool_calls") or []:
            f = c.get("function") or {}
            print(f"{(time.time()-t0)*1000:7.0f}  call[{c.get('index')}] {(f.get('name') or '')} {esc(f.get('arguments') or '')!r}")
        if ch.get("finish_reason"):
            print(f"{(time.time()-t0)*1000:7.0f}  finish={ch['finish_reason']}")
