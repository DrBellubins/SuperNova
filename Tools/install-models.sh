#!/usr/bin/env bash
# Register the images this project knows by name, and choose which one `sn` loads when no model is
# named (Docs/custom-quant-plan.md §5.1).
#
# There is no registry in the engine: `$SN_HOME/models/<alias>` are symlinks and
# `$SN_HOME/models/default` is a symlink to one of them, so "the default" is one `ln -sfn` and
# rollback is one more. This script only creates symlinks — it never copies or moves a 5 GB file.
#
#   Tools/install-models.sh                      register everything found, default = q4_k_m
#   Tools/install-models.sh --default q4ag-src   the fast image instead (see the gate note below)
#   Tools/install-models.sh --q4_k_m /path/to/SenseNova-Loop-9B-Q4_K_M.gguf
#   Tools/install-models.sh --home /elsewhere    register somewhere other than the repository
#
# Where the registrations go: `$SN_HOME` if it is set, else `<repo>/.sn-home`. A checkout therefore
# carries its own model registrations, and nothing outside the repository has to exist for `sn` to
# find an image by name (the engine looks for `.sn-home/models` by the same ancestor search it uses
# for every other default asset, `sn-core::paths`). `--home ~/.local/share/sensenova` puts them back
# in the XDG directory, which is where a machine that runs several checkouts may want them.
#
# Why the default is `q4_k_m` and not the source-native image: the q4_ag128 image from source is
# +33.83 % t/s and a bit-faithful 4-bit encoding of the checkpoint, but its perplexity gate G3 is
# red (10.859 against a ≤ 10.44 kill switch, `Docs/custom-quant-plan.md` §10.2). The default is the
# image that passes its quality gates; flipping it is `--default q4ag-src`.
set -uo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HOME_DIR=${SN_HOME:-$REPO/.sn-home}
MODELS=$HOME_DIR/models
DEFAULT=q4_k_m

# Where an image may live. The engine looks at $SN_MODEL_DIR and at its own build directories;
# this list is the same idea for a first install, when nothing is registered yet.
MODEL_DIRS=("${SN_MODEL_DIR:-}" "$HOME/Documents/AI/Models/SenseLoop" "$HOME/Documents/AI/Models")

declare -A WANT=(
  [q4_k_m]=SenseNova-Loop-9B-Q4_K_M.gguf
  [q4ag-src]=SenseNova-Loop-9B-q4ag-src.gguf
  [q4ag-double]=SenseNova-Loop-9B-q4ag.gguf
)
# Built images are found under the repository without being told where it is.
BUILD_DIRS=("$REPO/Engine/target/q4ag-src" "$REPO/Engine/target/q4ag" "$REPO/Engine/target")

OVER=()
while [ $# -gt 0 ]; do
  case "$1" in
    --default) DEFAULT=$2; shift 2 ;;
    --q4_k_m|--q4ag-src|--q4ag-double) OVER=("${OVER[@]}" "${1#--}=$2"); shift 2 ;;
    --home) HOME_DIR=$2; MODELS=$HOME_DIR/models; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "install-models: unknown argument $1" >&2; exit 2 ;;
  esac
done

find_file() { # $1 = alias
  local alias=$1 f=${WANT[$1]} d
  for kv in "${OVER[@]}"; do
    if [ "${kv%%=*}" = "$alias" ]; then echo "${kv#*=}"; return 0; fi
  done
  for d in "${MODEL_DIRS[@]}" "${BUILD_DIRS[@]}"; do
    [ -n "$d" ] && [ -f "$d/$f" ] && { echo "$d/$f"; return 0; }
  done
  return 1
}

mkdir -p "$MODELS"
from_where='repository .sn-home ($SN_HOME is unset)'
[ -n "${SN_HOME:-}" ] && from_where='$SN_HOME'
echo "registering under $MODELS  [from $from_where]"
found=()
for alias in q4_k_m q4ag-src q4ag-double; do
  if src=$(find_file "$alias"); then
    ln -sfn "$src" "$MODELS/$alias"
    printf '  %-13s -> %s\n' "$alias" "$src"
    found+=("$alias")
  else
    rm -f "$MODELS/$alias"
    printf '  %-13s not found (looked in %s)\n' "$alias" "${MODEL_DIRS[*]} ${BUILD_DIRS[*]}"
  fi
done

if [ ! -e "$MODELS/$DEFAULT" ]; then
  echo "install-models: no image registered as $DEFAULT; nothing to point 'default' at." >&2
  echo "  pass --$DEFAULT <path> to register it." >&2
  exit 1
fi
# `default` points at the image itself, not at another symlink: every banner then prints the path it
# really opened.
ln -sfn "$(readlink -f "$MODELS/$DEFAULT")" "$MODELS/default"
printf '\ndefault: %s -> %s -> %s\n' "$MODELS/default" "$DEFAULT" "$(readlink -f "$MODELS/default")"
