#!/usr/bin/env bash
# Week-2 benchmark: slot restore vs cold re-prefill on a live llama-server.
#
# Prereqs:
#   llama-server running with --slot-save-path <dir> (ideally the zram mount
#   from setup_zram.sh), e.g.:
#     llama-server -m <model>.gguf -c 8192 -np 1 \
#         --slot-save-path /var/cache/kvswapd --port 8080
#
# Usage:  tools/bench.sh
# Env:    LLAMA_PORT=8080  SLOT=0  N_PREDICT=8  PARAS=80  FILE=bench-slot-0.kv
set -uo pipefail

PORT="${LLAMA_PORT:-8080}"
SLOT="${SLOT:-0}"
N_PREDICT="${N_PREDICT:-8}"
PARAS="${PARAS:-80}"
FILE="${FILE:-bench-slot-${SLOT}.kv}"
BASE="http://127.0.0.1:${PORT}"

if ! curl --noproxy '*' --max-time 2 -sf "${BASE}/health" >/dev/null; then
  echo "llama-server not reachable at ${BASE}" >&2
  exit 1
fi

PROMPT="$(yes 'The quick brown fox jumps over the lazy dog. ' | head -n "${PARAS}" | tr -d '\n')"
BODY="{\"prompt\": \"${PROMPT}\", \"n_predict\": ${N_PREDICT}, \"slot_id\": ${SLOT}}"

post() { # path json -> prints time_total seconds; dumps body on odd replies
  local path="$1" body="$2" out t
  out=$(mktemp)
  t=$(curl --noproxy '*' -s -o "${out}" -w '%{time_total}' -X POST "${BASE}${path}" \
        -H 'Content-Type: application/json' -d "${body}")
  if ! grep -q '"success"\|"text"\|content' "${out}"; then
    echo "WARN: unexpected response from ${path}:" >&2
    head -c 500 "${out}" >&2; echo >&2
  fi
  rm -f "${out}"
  echo "${t}"
}

echo "=== llama-swapd bench: restore vs cold re-prefill ==="
echo "server=${BASE} slot=${SLOT} prompt_chars=${#PROMPT}"

T_PREFILL=$(post "/completion" "${BODY}")
echo "1. cold prefill (prime):                      ${T_PREFILL}s"

T_SAVE=$(post "/slots/${SLOT}?action=save" "{\"filename\": \"${FILE}\"}")
echo "2. slot save:                                 ${T_SAVE}s"

post "/slots/${SLOT}?action=erase" "{}" >/dev/null
echo "3. slot erase: KV freed"

T_REPREFILL=$(post "/completion" "${BODY}")
echo "4. same prompt after erase (cold re-prefill): ${T_REPREFILL}s"

T_RESTORE=$(post "/slots/${SLOT}?action=restore" "{\"filename\": \"${FILE}\"}")
echo "5. slot restore:                              ${T_RESTORE}s"

T_CONT=$(post "/completion" "${BODY}")
echo "6. same prompt after restore (warm):          ${T_CONT}s"

awk -v a="${T_REPREFILL}" -v b="${T_RESTORE}" -v c="${T_CONT}" 'BEGIN {
  printf "\nspeedup restore-vs-reprefill: %.2fx  ((%.3fs reprefill) / (%.3fs restore + %.3fs next request))\n", a/(b+c), a, b, c
}'
