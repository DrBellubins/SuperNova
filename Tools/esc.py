#!/usr/bin/env python3
"""Print a file (or stdin) with the model's marker tokens made inert.

The chat template and its rendered prompts are full of the checkpoint's control pieces. Printed
verbatim into a terminal, a log, or an agent transcript, they read as the end of a turn: a 2 KB
template can cut a session short, and a diff of one is unreadable. This tool maps `<|x|>` to
`<·x·>` and shows newlines as `\n` on one line (or keeps them with --lines).

  python3 Tools/esc.py file...            # or stdin
  python3 Tools/esc.py --lines file       # keep real line breaks
"""
import re
import sys

args = [a for a in sys.argv[1:] if a != "--lines"]
keep = "--lines" in sys.argv[1:]

for name in args or ["-"]:
    data = sys.stdin.buffer.read() if name == "-" else open(name, "rb").read()
    if not keep:
        data = data.replace(b"\n", b"\\n")
    text = data.decode("utf-8", "replace")
    sys.stdout.write(re.sub(r"<\|(.{0,40}?)\|>", r"<\1·>", text))
    sys.stdout.write("\n")
