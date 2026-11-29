#!/usr/bin/env python3
"""Tools/talk.py — a terminal chat client for `sn serve`.

    Tools/talk.py                                       # http://127.0.0.1:8080
    Tools/talk.py --port 8137 -n 1024 "what is 12*13?"  # one-shot, then exit
    Tools/talk.py --thinking                            # show the reasoning block as it streams
    Tools/talk.py --no-stream                           # wait for the whole turn

Stdlib only, like everything else in this repo. This is a client, not a gate:
`Tools/openai-check.py` tests the contract, this is what you use to talk to the model.

What it adds over `curl`:

* a `messages` transcript, resent every turn, with `user` set to a session key so the server keeps
  this conversation on one cache slot and reuses its prefix (watch `cache n/m` in the status line);
* live streaming of `content`;
* the reasoning split done locally. This checkpoint's template opens the thinking block inside the
  *prompt*, so a served completion starts mid-thought and never carries the opener that
  `sn-core::chat::parse_reply` waits for — the server therefore puts the whole reasoning block in
  `content`, `

 included (Docs/serving.md "Known gaps"). Hiding it here is a readability
  workaround for the client, not a fix for the server.

REPL commands: /help /reset /sys TEXT /thinking /stream /timings /model NAME /exit
"""

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

MARK_OPEN = "<" + "think>"
MARK_CLOSE = "<" + "/think>"


def args_parse():
    p = argparse.ArgumentParser(prog="talk.py", description=__doc__.splitlines()[0])
    p.add_argument("--url", help="base URL (default http://HOST:PORT)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model", help="sent as `model`; the server is lenient in single-model mode")
    p.add_argument("--session", help="session key for prefix reuse (default: one per process)")
    p.add_argument("--api-key", default=os.environ.get("SN_API_KEY"))
    p.add_argument("-n", "--max-tokens", type=int, default=1024)
    p.add_argument("--temp", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--min-p", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--sys", help="system prompt")
    p.add_argument("--thinking", action="store_true", help="show the reasoning block")
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--no-timings", action="store_true")
    p.add_argument("prompt", nargs="*", help="with a prompt: ask once and exit")
    return p.parse_args()


class Client:
    def __init__(self, a):
        self.base = (a.url or f"http://{a.host}:{a.port}").rstrip("/")
        self.a = a
        self.messages = [{"role": "system", "content": a.sys}] if a.sys else []
        self.session = a.session or f"talk-{os.getpid()}"
        self.thinking = a.thinking
        self.stream = not a.no_stream
        self.timings = not a.no_timings

    # ---- HTTP ---------------------------------------------------------------------------------
    def request(self, body):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        if self.a.api_key:
            req.add_header("Authorization", "Bearer " + self.a.api_key)
        return urllib.request.urlopen(req, timeout=3600)

    def body_for(self, messages):
        b = {
            "messages": messages,
            "max_tokens": self.a.max_tokens,
            "stream": self.stream,
            "user": self.session,  # the session key: one cache slot per conversation
        }
        if self.stream:
            # Without this the last SSE chunk carries no `usage`, and the status line has nothing to
            # report about prefix reuse — the one number worth seeing while you chat.
            b["stream_options"] = {"include_usage": True}
        for k, v in (
            ("model", self.a.model),
            ("temperature", self.a.temp),
            ("top_p", self.a.top_p),
            ("top_k", self.a.top_k),
            ("min_p", self.a.min_p),
            ("seed", self.a.seed),
        ):
            if v is not None:
                b[k] = v
        return b

    def turn(self, text):
        """One round trip. The transcript only records a turn that completed."""
        msgs = self.messages + [{"role": "user", "content": text}]
        shown = self.reply(self.request(self.body_for(msgs)))
        self.messages = msgs + [{"role": "assistant", "content": shown}]
        return shown

    # ---- one turn, buffered -------------------------------------------------------------------
    def reply_sync(self, resp):
        with resp as r:
            d = json.load(r)
        ch = d["choices"][0]
        msg = ch["message"]
        for c in msg.get("tool_calls") or []:
            fn = c["function"]
            print(f"  tool call: {fn['name']}({fn['arguments']})")
        shown, reasoning = split(msg.get("content") or "", msg.get("reasoning_content"))
        if reasoning and self.thinking:
            print(dim("thinking: " + one_line(reasoning)))
        print(shown)
        if self.timings:
            print(status(d.get("usage"), d.get("timings"), ch.get("finish_reason"), 0.0))
        return shown

    # ---- one turn, streamed -------------------------------------------------------------------
    def reply_stream(self, resp):
        buf = ""          # every `content` delta, concatenated
        reasoning = ""    # every `reasoning_content` delta, concatenated
        printed = 0       # bytes of `buf` already written as prose
        ans = -1          # where prose starts inside `buf`; -1 until the close marker is seen
        hint = False
        finish = usage = timings = None
        t0 = time.time()

        def flush():
            """Write whatever of `buf` is now known to be prose."""
            nonlocal printed, hint
            if ans < 0:
                return
            lo = max(printed, ans)
            if len(buf) > lo:
                if not hint and lo > 0:
                    hint = True
                    write(dim("thinking… " if not self.thinking else "answer: "))
                    while lo < len(buf) and buf[lo] in " \n":  # the blank line after the marker
                        lo += 1
                write(buf[lo:])
                printed = len(buf)

        with resp as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                d = json.loads(payload)
                usage = d.get("usage") or usage
                timings = d.get("timings") or timings
                ch = (d.get("choices") or [{}])[0]
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning += delta["reasoning_content"]
                    # The server did the split: everything in `buf` is prose from token one.
                    if ans < 0:
                        ans = 0
                    if self.thinking:
                        write(dim(delta["reasoning_content"]))
                if delta.get("content"):
                    buf += delta["content"]
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                if ans < 0:
                    # Nothing is shown until the thinking block's close marker arrives: until then a
                    # half-seen answer's first words would flash on screen as reasoning.
                    ans = answer_start(buf)
                    if ans < 0 and self.thinking:
                        write(dim(buf[printed:]))
                        printed = len(buf)
                flush()
        if ans < 0:
            # Never saw the close marker: the turn is all thinking, or the server never framed one.
            shown, local = split(buf, None)
            reasoning = reasoning or local
            if shown and not self.thinking:
                print(shown)
            elif not buf.strip():
                print(dim("(empty completion)"))
            else:
                print(dim(f"(no prose outside the thinking block — {len(buf)} bytes of reasoning)"))
        else:
            flush()  # the tail of the answer, held back until the stream ended
            shown = buf[max(ans, 0):].strip()
            if not buf.endswith("\n"):
                write("\n")
        if self.timings:
            print(status(usage, timings, finish, time.time() - t0))
        return shown

    def reply(self, resp):
        return self.reply_sync(resp) if not self.stream else self.reply_stream(resp)

    # ---- REPL ---------------------------------------------------------------------------------
    def repl(self):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                if r.read().strip() != b"OK":
                    raise OSError(f"unexpected /health body: {r.read()!r}")
        except Exception as e:  # noqa: BLE001 — a one-line reason beats a traceback
            sys.stderr.write(f"cannot reach sn serve at {self.base}: {e}\n" "start it with:\n" f"  Engine/target/release/sn serve <model.gguf> --port {self.a.port}\n")
            return 1
        sys.stderr.write(
            f"sn → {self.base}  session {self.session}  -n {self.a.max_tokens}  "
            f"{'stream' if self.stream else 'buffered'}  "
            f"{'thinking shown' if self.thinking else 'thinking hidden'}   (/help, Ctrl-D leaves)\n"
        )
        while True:
            try:
                line = input("\033[36myou ›\033[0m " if sys.stdin.isatty() else "you > ")
            except EOFError:
                sys.stderr.write("\n")
                return 0
            text = line.strip()
            if not text:
                continue
            if text.startswith("/"):
                if self.command(text):
                    return 0
                continue
            while text.endswith("\\"):  # a trailing backslash continues on the next line
                text = text[:-1].rstrip() + "\n"
                try:
                    text += input("   " if not sys.stdin.isatty() else "… ")
                except (EOFError, KeyboardInterrupt):
                    break
            try:
                self.turn(text)
            except urllib.error.HTTPError as e:
                sys.stderr.write(f"server {e.code}: {e.read().decode('utf-8', 'replace')[:400]}\n")
            except (OSError, socket.timeout) as e:
                sys.stderr.write(f"{e}\n")
            except KeyboardInterrupt:
                sys.stderr.write("\n(interrupted; the turn was not recorded)\n")

    def command(self, text):
        name, _, rest = text.partition(" ")
        name = name.lower()
        if name in ("/exit", "/quit", "/q"):
            return True
        if name == "/help":
            sys.stderr.write(
                "/reset          forget the transcript, take a fresh session key\n"
                "/sys TEXT       set the system prompt\n"
                "/thinking       show the reasoning block instead of hiding it\n"
                "/stream         toggle streaming\n"
                "/timings        toggle the per-turn status line\n"
                "/model NAME     send a model id\n"
                "/exit           leave\n"
            )
        elif name == "/reset":
            self.messages = [{"role": "system", "content": self.a.sys}] if self.a.sys else []
            self.session = f"talk-{os.getpid()}-{int(time.time())}"
            sys.stderr.write(f"transcript cleared; session {self.session}\n")
        elif name == "/sys":
            if self.messages and self.messages[0]["role"] == "system":
                self.messages[0]["content"] = rest
            else:
                self.messages.insert(0, {"role": "system", "content": rest})
            sys.stderr.write("system prompt set\n")
        elif name == "/thinking":
            self.thinking = not self.thinking
            sys.stderr.write(f"thinking {'shown' if self.thinking else 'hidden'}\n")
        elif name == "/stream":
            self.stream = not self.stream
            sys.stderr.write(f"{'streaming' if self.stream else 'buffered'}\n")
        elif name == "/timings":
            self.timings = not self.timings
            sys.stderr.write(f"timings {'on' if self.timings else 'off'}\n")
        elif name == "/model":
            self.a.model = rest or None
            sys.stderr.write(f"model {self.a.model or '(server default)'}\n")
        else:
            sys.stderr.write(f"unknown command {name} (try /help)\n")
        return False


# ---- text helpers --------------------------------------------------------------------------------
def answer_start(buf):
    """Where the prose begins: just past the thinking block's close marker, or -1 if unseen."""
    c = buf.find(MARK_CLOSE)
    if c < 0:
        return -1
    return c + len(MARK_CLOSE)


def split(content, reasoning=None):
    """(prose to show, the reasoning) — the local half of a split the server does not do yet."""
    if reasoning is None and MARK_OPEN in content:
        a = content.index(MARK_OPEN) + len(MARK_OPEN)
        rest = content[a:]
        if MARK_CLOSE in rest:
            b = rest.index(MARK_CLOSE)
            reasoning = rest[:b]
            content = content[: a - len(MARK_OPEN)] + rest[b + len(MARK_CLOSE) :]
        else:
            reasoning, content = rest, ""
    return content.strip(), (reasoning.strip() if reasoning else "")


def one_line(s, n=160):
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"


def dim(s):
    return "\033[2m" + s + "\033[0m" if sys.stdout.isatty() else ""


def write(s):
    sys.stdout.write(s)
    sys.stdout.flush()


def status(usage, timings, finish, secs):
    u = usage or {}
    t = timings or {}
    n = u.get("completion_tokens") or t.get("predicted_n") or 0
    tp = t.get("predicted_per_second") or (n / secs if secs > 0 else 0)
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", t.get("cache_n", 0))
    parts = [f"{n} tok", f"{tp:.1f} t/s", f"cache {cached}/{u.get('prompt_tokens', '?')}"]
    if finish:
        parts.append(finish)
    return "· " + " · ".join(parts)


def main():
    a = args_parse()
    c = Client(a)
    if a.prompt:
        c.turn(" ".join(a.prompt))
        return 0
    return c.repl()


if __name__ == "__main__":
    sys.exit(main())
