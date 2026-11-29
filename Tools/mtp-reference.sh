#!/bin/bash
# Tools/mtp-reference.sh — measure the *reference* implementation's MTP acceptance on our model file.
#
# Why this exists: "is MTP slow because of the model, the quantization, or our engine?" is not
# answerable from our own acceptance number. llama.cpp's `draft acceptance` depends on the weights and
# on how the draft is wired, not on the backend's speed, so the same GGUF run through the fork is the
# oracle for "what acceptance should these weights give". Numbers measured with this script on the card
# of record are in Docs/bench.md §8.7.
#
# usage: Tools/mtp-reference.sh <port> [extra llama-server args...]
#   Tools/mtp-reference.sh 8153 --spec-type none
#   Tools/mtp-reference.sh 8154 --spec-type draft-mtp --spec-draft-n-max 1
#
# Reads the fork's log afterwards for:
#   draft acceptance = a/b, mean len   -> speculation quality
#   eval time ... tokens per second     -> throughput on that backend
#   "model has unused tensor blk.N.nextn.*" -> the MTP head was NOT loaded (spec not wired for the arch)
set -u
F=${LLAMA_FORK:-$HOME/Documents/Github/llama.cpp-opensensenova}
M=${SN_MODEL:-$HOME/Documents/AI/Models/SenseLoop/SenseNova-Loop-9B-Q4_K_M.gguf}
PORT=$1; shift
LONG=$(python3 - <<'PY'
para = ("The measurement notes describe a speculative decode cycle in which one multi-token prediction "
        "block drafts the next token and a single trunk pass verifies it, and they record that the second "
        "token row costs more than half of a first row because the weight pass is shared only partially. ")
print("Explain in your own words what the notes above say about speculative decoding.\n\n" + (para * 9))
PY
)
# SN_PROMPT_FILE replaces the paraphrase prompt with the contents of a file, so the fork can be asked
# the *same* prompt our own gate runs (e.g. the detokenised Docs/golden/tokens/phase9-prompt.ids). The
# acceptance figure is only comparable when both engines see the same text - the paraphrase above is
# nearly a copy of its own context, which makes it far more predictable than free-form prose.
if [ -n "${SN_PROMPT_FILE:-}" ]; then
  LONG=$(cat "$SN_PROMPT_FILE")
  echo "prompt: $SN_PROMPT_FILE ($(wc -c <<< "$LONG") bytes)"
fi
ARGS=("--model" "$M" "--host" 127.0.0.1 "--port" "$PORT" "--ctx-size" 2048 "--n-gpu-layers" 99
      "--flash-attn" "on" "--temp" "0" "--seed" "42" "--no-webui" "--no-context-shift"
      "--jinja" "--reasoning" "off")
LOG=/tmp/mtp-reference-$PORT.log
"$F/build/bin/llama-server" "${ARGS[@]}" "$@" > "$LOG" 2>&1 &
SRV=$!
ok=""
for _ in $(seq 1 180); do
  s=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null)
  [ "$s" = "200" ] && { ok=1; break; }
  sleep 1
done
if [ -z "$ok" ]; then echo "server did not start - $LOG"; tail -5 "$LOG"; kill $SRV 2>/dev/null; exit 1; fi
# two requests: the first warms the graphs, the second is the reported one.
for _ in 1 2; do
  curl -s "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' -d "$(
    python3 -c 'import json,sys; print(json.dumps({"prompt": sys.stdin.read(), "n_predict": 64, "temperature": 0, "cache_prompt": False}))' <<< "$LONG")" \
    > /tmp/mtp-reference-$PORT-res.json
done
sleep 1
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
echo "log: $LOG"
grep -iE "draft acceptance|eval time|creating MTP|unused tensor blk\.[0-9]+\.nextn" "$LOG" | tail -12
