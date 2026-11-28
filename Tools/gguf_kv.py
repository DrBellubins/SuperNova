#!/usr/bin/env python3
"""Dump GGUF metadata KV pairs without flooding the terminal.

Long string values (the chat template, the BOS/EOS strings) are reported by length and written to a
file with --write-str <prefix> instead of being printed, so running this tool can never spill a
10 KB template into a terminal or an agent transcript.

  python3 Tools/gguf_kv.py <model.gguf> [substring filter] [--all] [--write-str KEY=path ...]
"""
import sys, struct


def rstr(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)


def rval(f, t):
    import struct as S
    if t == 0:
        return S.unpack("<B", f.read(1))[0]
    if t == 1:
        return S.unpack("<b", f.read(1))[0]
    if t == 2:
        return S.unpack("<H", f.read(2))[0]
    if t == 3:
        return S.unpack("<h", f.read(2))[0]
    if t == 4:
        return S.unpack("<I", f.read(4))[0]
    if t == 5:
        return S.unpack("<i", f.read(4))[0]
    if t == 6:
        return S.unpack("<f", f.read(4))[0]
    if t == 7:
        return S.unpack("<?", f.read(1))[0]
    if t == 8:
        return rstr(f)
    if t == 9:
        et = S.unpack("<I", f.read(4))[0]
        n = S.unpack("<Q", f.read(8))[0]
        return [rval(f, et) for _ in range(n)]
    if t == 10:
        return S.unpack("<Q", f.read(8))[0]
    if t == 11:
        return S.unpack("<q", f.read(8))[0]
    if t == 12:
        return S.unpack("<d", f.read(8))[0]
    raise ValueError("type %d" % t)


def main():
    path = sys.argv[1]
    filt = None
    show_all = "--all" in sys.argv
    writes = []
    for a in sys.argv[2:]:
        if a == "--all":
            continue
        if "=" in a:
            writes.append(a.lstrip("-"))
        else:
            filt = a
    out = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n_kv):
            k = rstr(f).decode()
            t = struct.unpack("<I", f.read(4))[0]
            v = rval(f, t)
            out[k] = v
    for k, v in sorted(out.items()):
        if filt and filt not in k:
            continue
        if isinstance(v, list):
            print("%s = array[%d] len=%d" % (k, len(v), sum(len(str(x)) for x in v)))
        elif isinstance(v, bytes):
            s = v.decode("utf-8", "replace")
            if len(s) > 120 and k not in dict((w.split("=", 1)[0], w.split("=", 1)[1]) for w in writes):
                print("%s = str(%d bytes)" % (k, len(v)))
            else:
                print("%s = %r" % (k, s))
        else:
            print("%s = %r" % (k, v))
        if not show_all and isinstance(v, list) and len(v) > 40:
            pass
    for k, p in [w.split("=", 1) for w in writes]:
        if k in out and isinstance(out[k], bytes):
            with open(p, "wb") as g:
                g.write(out[k])
            print("wrote %s -> %s (%d bytes)" % (k, p, len(out[k])))


main()
