"""Which image the checker scripts run against — the tools' half of `sn`'s default (§5.1).

The engine owns the order (`--model` → `$SN_MODEL` → `$SN_HOME/models/default`, `sn-core::paths`).
A script that hard-codes a path silently tests a different model than the one `sn` loads, so every
checker asks here instead:

    $SN_MODEL                       the operator's override, same as the engine's
    `sn model`                      the engine's own answer, including `$SN_HOME/models/default`
    FALLBACK                        the Q4_K_M release, so a machine with nothing configured still
                                    runs the gates it always ran

`--model` on the command line still wins everywhere: callers pass it explicitly and this is only the
default. `SN_BIN` points at a built `sn` when the default location is not it.
"""

import os
import shutil
import subprocess

FALLBACK = os.path.expanduser("~/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf")

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)


def sn_bin():
    """The `sn` binary to ask. Prefers the workspace release build, then a debug one, then PATH."""
    env = os.environ.get("SN_BIN")
    if env:
        return env
    for p in (
        os.path.join(_REPO, "Engine", "target", "release", "sn"),
        os.path.join(_REPO, "Engine", "target", "debug", "sn"),
    ):
        if os.access(p, os.X_OK):
            return p
    return shutil.which("sn")


def ask(args):
    """Run `sn model ...`, or None if there is no engine to ask."""
    sn = sn_bin()
    if not sn:
        return None
    try:
        r = subprocess.run([sn, "model"] + args, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip()
    return out if r.returncode == 0 and out else None


def model(explicit=None):
    """The image to run against. `explicit` (a `--model` flag) always wins.

    The answer is always a path: an `SN_MODEL=q4_k_m` alias is handed to the engine, because a
    script that goes on to `open()` or `os.path.exists()` the result cannot use a name."""
    if explicit:
        return ask(["--model", explicit]) or explicit
    env = os.environ.get("SN_MODEL")
    if env:
        return ask(["--model", env]) or env
    return ask([]) or FALLBACK


def argv_help():
    return "Model defaults to $SN_MODEL, then the image `sn` would load, then the Q4_K_M release."
