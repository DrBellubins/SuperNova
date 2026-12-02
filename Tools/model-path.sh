#!/usr/bin/env bash
# Print the image the checkers should run against: $SN_MODEL, else whatever `sn` would load
# ($SN_HOME/models/default, or an image name like `q4_k_m`), else the Q4_K_M release.
# The engine owns that order (`sn-core::paths`); this is the shell half of asking it.
# Tools/model_path.py is the same thing for the python checkers.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SN=${SN_BIN:-}
[ -z "$SN" ] && for c in "$REPO/Engine/target/release/sn" "$REPO/Engine/target/debug/sn"; do
  [ -x "$c" ] && SN=$c && break
done

# Always a path: an `SN_MODEL=q4_k_m` alias is handed to the engine, because a script that goes on
# to test -f the result cannot use a name.
if [ -n "$SN" ] && out=$("$SN" model ${SN_MODEL:+--model "$SN_MODEL"} 2>/dev/null); then
  echo "$out"
elif [ -n "${SN_MODEL:-}" ]; then
  echo "$SN_MODEL"
else
  echo "$HOME/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf"
fi
