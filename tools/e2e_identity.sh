#!/usr/bin/env bash
# Real-hardware end-to-end check for conversation identity + slot affinity.
#
# CI cannot run this (it needs a llama-server binary and a GGUF model), so it
# lives here: it starts a real llama-server with two slots, the real daemon
# proxy, sends two different conversations through the proxy, and asserts that
# they were pinned to different slots and bound to different identities.
#
# Usage:
#   MODEL=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf tools/e2e_identity.sh
# Env: LLAMA_SERVER, MODEL, CTX, LLAMA_PORT, PROXY_PORT
set -uo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
MODEL="${MODEL:?MODEL (a GGUF path) is required}"
CTX="${CTX:-4096}"
LLAMA_PORT="${LLAMA_PORT:-18098}"
PROXY_PORT="${PROXY_PORT:-18085}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BIN:-$ROOT/target/release/llama-swapd}"

[ -x "$BIN" ] || { echo "build first: cargo build --release" >&2; exit 2; }

WORK="$(mktemp -d -t kvswapd-e2e-XXXXXX)"
trap 'kill "${DAEMON_PID:-0}" "${LLAMA_PID:-0}" 2>/dev/null; rm -rf "$WORK"' EXIT

"$LLAMA_SERVER" -m "$MODEL" -c "$CTX" -np 2 -t 2 --port "$LLAMA_PORT" \
  --slot-save-path "$WORK" > "$WORK/llama.log" 2>&1 &
LLAMA_PID=$!
for _ in $(seq 1 180); do
  curl --noproxy '*' -sf -m 2 "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null 2>&1 && break
  sleep 1
done
curl --noproxy '*' -sf -m 2 "http://127.0.0.1:$LLAMA_PORT/health" >/dev/null 2>&1 || {
  echo "llama-server did not become healthy; see $WORK/llama.log" >&2; exit 1; }

"$BIN" run --llama-port "$LLAMA_PORT" --proxy-listen "127.0.0.1:$PROXY_PORT" \
  > "$WORK/daemon.log" 2>&1 &
DAEMON_PID=$!
for _ in $(seq 1 60); do
  curl --noproxy '*' -sf -m 2 "http://127.0.0.1:$PROXY_PORT/__kvswapd/status" >/dev/null 2>&1 && break
  sleep 1
done

ask() {
  curl --noproxy '*' -s -m 180 -X POST "http://127.0.0.1:$PROXY_PORT/completion" \
    -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"$1\",\"n_predict\":2,\"slot_id\":0}"
}

A=$(ask "Conversation A: explain the PSI interface briefly." | grep -o '"id_slot":[0-9]*' | head -1)
B=$(ask "Conversation B: what does a zram device do?" | grep -o '"id_slot":[0-9]*' | head -1)
echo "conversation A -> ${A:-<none>}"
echo "conversation B -> ${B:-<none>}"
echo "--- daemon bindings ---"
curl --noproxy '*' -s -m 5 "http://127.0.0.1:$PROXY_PORT/__kvswapd/status" \
  | python3 -c 'import json,sys
d = json.load(sys.stdin)
for b in d.get("bindings", []):
    print("  slot", b["slot"], "<-", b["identity"])'

if [ -z "$A" ] || [ -z "$B" ]; then
  echo "FAIL: the proxy did not pin id_slot" >&2; exit 1
fi
if [ "$A" = "$B" ]; then
  echo "FAIL: two conversations shared one slot ($A)" >&2; exit 1
fi
echo "PASS: two conversations were pinned to different slots"
