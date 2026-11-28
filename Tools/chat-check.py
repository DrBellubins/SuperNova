#!/usr/bin/env python3
"""Phase 10.2 gate: `sn chat --render` vs the GGUF's own jinja template.

  python3 Tools/chat-check.py --freeze        # freeze Docs/golden/chat/*.prompt from the oracle
  python3 Tools/chat-check.py                 # compare sn's output with the frozen reference
  python3 Tools/chat-check.py --vs-oracle     # compare with the oracle live (needs the fork build)
  python3 Tools/chat-check.py -q              # one line
  python3 Tools/chat-check.py --only 06-tool-call-round-trip

For each request in Docs/golden/chat/ there is either a `.prompt` file, which holds the exact bytes
the reference renders, or a `.reject` file, which records that the reference refuses the request (and
is what the server will answer with a 400). The Rust test `phase10::chat_corpus_matches_the_frozen_
prompts` checks the same files without the fork; this tool is how they were produced, and `--vs-oracle`
re-derives them when the fork is available.

Nothing here prints the template verbatim. The rendered prompts are full of the checkpoint's control
pieces, which read as the end of a conversation to a terminal or a transcript; every diff goes through
`esc()` first, the same transformation as Tools/esc.py.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "Docs", "golden", "chat")
SN = os.path.join(ROOT, "Engine", "target", "release", "sn")
CHAT_REF = os.path.join(ROOT, "Tools", "chat-ref")
MODEL = os.environ.get(
    "SN_MODEL",
    os.path.expanduser("~/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf"),
)


def esc(b: bytes) -> str:
    """Make the marker pieces inert and newlines visible, as Tools/esc.py does."""
    t = b.decode("utf-8", "replace").replace("\n", "\\n")
    return re.sub(r"<\|(.{0,40}?)\|>", r"<\1·>", t)


def show_diff(a: bytes, b: bytes) -> str:
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    return (
        "first difference at byte %d (reference %d bytes, ours %d)\n  reference: %s\n  ours:      %s"
        % (i, len(a), len(b), esc(a[max(0, i - 90):i + 90]), esc(b[max(0, i - 90):i + 90]))
    )


def run(cmd):
    p = subprocess.run(cmd, capture_output=True)
    return p.returncode, p.stdout, p.stderr


def ours(name: str, workdir: str):
    """(bytes, rejected) for one case as `sn chat --render` renders it."""
    out = os.path.join(workdir, name + ".prompt")
    if os.path.exists(out):
        os.remove(out)
    code, _, err = run([SN, "chat", "--render", "--out", workdir, os.path.join(CORPUS, name + ".json")])
    if code != 0:
        return None, err.decode("utf-8", "replace").strip()
    if not os.path.exists(out):
        return None, err.decode("utf-8", "replace").strip()
    return open(out, "rb").read(), None


def main():
    argv = sys.argv[1:]
    freeze = "--freeze" in argv
    live = "--vs-oracle" in argv
    quiet = "-q" in argv
    only = [a for a in argv if a.startswith("--only=")]
    only = [a.split("=", 1)[1] for a in only] or None
    if not os.path.exists(SN):
        sys.exit(f"{SN} missing — (cd Engine && cargo build --release)")

    import tempfile

    names = sorted(f[:-5] for f in os.listdir(CORPUS) if f.endswith(".json"))
    if only:
        names = [n for n in names if any(n.startswith(o) for o in only)]
    ok, bad, missing = 0, [], []
    with tempfile.TemporaryDirectory() as td:
        for name in names:
            ref_path = os.path.join(CORPUS, name + ".prompt")
            rej_path = os.path.join(CORPUS, name + ".reject")
            if live or freeze:
                code, out, err = run([CHAT_REF, MODEL, os.path.join(CORPUS, name + ".json")])
                want = None if code != 0 else out
                why = err.decode("utf-8", "replace").splitlines()[0] if code != 0 else ""
            else:
                want, why = (
                    open(ref_path, "rb").read() if os.path.exists(ref_path) else None,
                    "frozen rejection" if os.path.exists(rej_path) else None,
                )
                if not os.path.exists(ref_path) and not os.path.exists(rej_path):
                    missing.append(name)
                    continue
            got, rejected = ours(name, td)
            if freeze:
                for p in (ref_path, rej_path):
                    if os.path.exists(p):
                        os.remove(p)
                if want is None:
                    with open(rej_path, "w") as f:
                        f.write(why + "\n")
                    print(f"  {name}: rejected — {why}")
                else:
                    with open(ref_path, "wb") as f:
                        f.write(want)
                    print(f"  {name}: {len(want)} bytes")
                ok += 1
                continue
            if want is None and rejected is None:
                bad.append(f"{name}: reference rejects, ours renders")
            elif want is not None and rejected is not None:
                bad.append(f"{name}: ours rejected ({rejected}), reference renders {len(want)} bytes")
            elif want is None and rejected is not None:
                ok += 1  # both refuse
            elif want != got:
                bad.append(f"{name}:\n    " + show_diff(want, got))
            else:
                ok += 1
    if missing:
        print("no frozen reference for: " + ", ".join(missing))
    for b in bad:
        print("FAIL " + b)
    if quiet or not bad:
        print("%s %d/%d cases agree with the reference" % ("PASS" if not bad else "FAIL", ok, len(names)))
    sys.exit(1 if bad or missing else 0)


main()
