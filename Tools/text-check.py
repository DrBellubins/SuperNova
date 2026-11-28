#!/usr/bin/env python3
"""Phase 10.1 gate: `sn tokenize` / `sn detokenize` against the libllama oracles.

Both checks are differential — the reference tools are the spec, and they stay:

  encode     `sn tokenize <files…>` is id-identical to `Tools/tok <files…>`, file by file, over
             the text corpus (Docs/golden/text/) and, with --load-corpus, the Phase 2 golden
             prompts (Docs/golden/prompt-*.txt), whose ids are already frozen in
             Docs/golden/tokens/*.ids.
  round trip `sn detokenize` of those ids returns the corpus bytes, byte for byte, in the same
             concatenation order. Per-file ids are compared individually; the round trip is one
             stream because that is how a served reply comes back anyway.

  python3 Tools/text-check.py [--model M] [--sn PATH] [--only SUBSTR] [-q] [--load-corpus]
"""
import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("SN_MODEL", "/home/justin/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf")


def run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, **kw)
    if p.returncode != 0:
        sys.exit("FAILED: %s\n%s" % (" ".join(cmd), p.stderr.decode("utf-8", "replace")[-2000:]))
    return p.stdout


def split_ids(line):
    return [int(x) for x in line.replace(b",", b" ").split()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--sn", default=os.path.join(ROOT, "Engine", "target", "release", "sn"))
    ap.add_argument("--tok", default=os.path.join(ROOT, "Tools", "tok"))
    ap.add_argument("--only", default=None, help="substring filter on corpus file names")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--load-corpus", action="store_true", help="also check the golden prompts")
    ap.add_argument("--freeze", action="store_true",
                    help="write the ORACLE ids to Docs/golden/text/ids.json: the frozen form the "
                         "Rust test (crates/sn-core/tests/phase10.rs) is run against")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(ROOT, "Docs", "golden", "text", "*.txt")))
    if a.only:
        files = [f for f in files if a.only in os.path.basename(f)]
    if not files and not a.load_corpus:
        sys.exit("no corpus files under Docs/golden/text/")

    # One model load on each side, every file at once: --join / --ids are the one-line-per-file
    # forms of the two tools, so the two lists line up by position.
    mine = [split_ids(l) for l in run([a.sn, "tokenize", "--model", a.model, "--join"] + files).split(b"\n") if l.strip()]
    refs = [split_ids(l) for l in run([a.tok, "--ids", a.model] + files).split(b"\n") if l.strip()]
    if a.load_corpus:
        # The Phase 2 golden prompts, checked the same way as the text corpus. Their ids are not
        # frozen anywhere (Docs/golden/tokens/*.ids holds the sampled continuations, not the
        # prompt), so the oracle is Tools/tok on the same bytes.
        corpus = json.load(open(os.path.join(ROOT, "Docs", "golden", "corpus.json")))
        for i, p in enumerate(corpus["prompts"]):
            pf = os.path.join(ROOT, "Docs", "golden", "prompt-%d.txt" % i)
            assert open(pf).read() == p["text"], "%s is not the corpus text for %s" % (pf, p["id"])
            files.append(pf)
        mine += [split_ids(l) for l in run([a.sn, "tokenize", "--model", a.model, "--join"] + files[-len(corpus["prompts"]):]).split(b"\n") if l.strip()]
        refs += [split_ids(l) for l in run([a.tok, "--ids", a.model] + files[-len(corpus["prompts"]):]).split(b"\n") if l.strip()]

    # The other side of the /tokenize flag, same two tools: with parse_special off, CONTROL
    # pieces (<|im_start|>) become ordinary text and USER_DEFINED pieces (<think>, <tool_call>)
    # are still single tokens.
    mine2 = [split_ids(l) for l in run([a.sn, "tokenize", "--model", a.model, "--join",
                                        "--no-parse-special"] + files).split(b"\n") if l.strip()]
    refs2 = [split_ids(l) for l in run([a.tok, "--ids", "--no-parse-special", a.model] + files).split(b"\n") if l.strip()]

    if len(mine) != len(refs) or len(refs) != len(files):
        sys.exit("FAIL: %d files, %d sn outputs, %d oracle outputs" % (len(files), len(mine), len(refs)))

    names = [os.path.relpath(f, ROOT) for f in files]  # repo-relative: the frozen file is read back by path
    names = names + [n + "#ps=0" for n in names]  # the parse_special=false half

    fails, total = 0, 0
    for name, got, want in zip(names, mine + mine2, refs + refs2):
        total += len(got)
        if got != want:
            fails += 1
            print("MISMATCH %s: sn %d ids, oracle %d" % (name, len(got), len(want)))
            for i, (g, w) in enumerate(zip(got, want)):
                if g != w:
                    print("  first difference at id %d: got %d, want %d" % (i, g, w))
                    break
        elif not a.quiet:
            print("ok %s: %d ids identical" % (name, len(got)))

    # round trip, one stream in the same order as the files were read
    joined = " ".join(str(i) for ids in mine for i in ids).encode()
    back = run([a.sn, "detokenize", "--model", a.model], input=joined)
    expect = b"".join(open(f, "rb").read() for f in files)
    if back != expect:
        fails += 1
        print("ROUND TRIP: %d bytes in, %d bytes back" % (len(expect), len(back)))
        for i in range(min(len(expect), len(back))):
            if expect[i] != back[i]:
                print("  first difference at byte %d: want %r, got %r"
                      % (i, expect[max(0, i - 24):i + 8], back[max(0, i - 24):i + 8]))
                break
    elif not a.quiet:
        print("ok round trip: %d ids -> %d bytes, exact" % (total, len(back)))

    if a.freeze:
        out = os.path.join(ROOT, "Docs", "golden", "text", "ids.tsv")
        with open(out, "w") as f:
            f.write("# Phase 10.1 frozen oracle ids: one line per corpus file, "
                    "name<TAB>comma-separated ids, produced by Tools/tok.\n")
            f.write("# Regenerate with: python3 Tools/text-check.py --load-corpus --freeze\n")
            for n, r in sorted(zip(names, refs + refs2)):
                f.write("%s\t%s\n" % (n, ",".join(str(i) for i in r)))
        print("froze %d files / %d ids -> %s" % (len(names), sum(len(r) for r in refs), out))

    print("%s: %d files, %d ids, %d failures" % ("FAIL" if fails else "PASS", len(files), total, fails))
    return 1 if fails else 0


sys.exit(main())
