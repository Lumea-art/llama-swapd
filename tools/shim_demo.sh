#!/usr/bin/env bash
# End-to-end check for the LD_PRELOAD shim (block-granularity, V2a).
#
# Starts llama-server with libkvshim.so preloaded, asks the shim to MADV_PAGEOUT
# a chunk of the KV allocation, and proves the kernel actually moved those pages
# to swap: the process's Swap in smaps_rollup grows while its RSS shrinks, and
# the server keeps answering requests afterwards (the pages fault back in).
#
# Requires: a llama-server binary, a small GGUF, configured swap, and root for
# nothing (madvise on your own process needs no privilege).
#
# Usage:
#   MODEL=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf tools/shim_demo.sh
# Env: LLAMA_SERVER, MODEL, CTX, PORT, PAGES_MB
set -uo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
MODEL="${MODEL:?MODEL (a GGUF path) is required}"
CTX="${CTX:-8192}"
PORT="${PORT:-18098}"
PAGES_MB="${PAGES_MB:-32}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHIM="$ROOT/target/release/libkvshim.so"
if [ ! -f "$SHIM" ]; then
  echo "build the shim first: cargo build --release -p kvshim" >&2
  exit 2
fi
if ! awk '/^SwapTotal:/ { if ($2 > 0) found=1 } END { exit !found }' /proc/meminfo; then
  echo "no swap configured; MADV_PAGEOUT needs somewhere to put the pages" >&2
  exit 2
fi

SOCK="$(mktemp -u -t kvshim-XXXXXX.sock)"
WORK="$(mktemp -d -t kvshim-demo-XXXXXX)"
cleanup() { [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null; rm -rf "$WORK" "${SOCK:-}"; }
trap cleanup EXIT

LD_PRELOAD="$SHIM" KVSHIM_SOCK="$SOCK" "$LLAMA_SERVER" \
    -m "$MODEL" -c "$CTX" -np 1 -t 2 --port "$PORT" --slot-save-path "$WORK" \
    > "$WORK/server.log" 2>&1 &
SERVER_PID=$!

for _ in $(seq 1 180); do
  curl --noproxy '*' -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 1
done
if ! curl --noproxy '*' -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "llama-server did not become healthy; see $WORK/server.log" >&2
  tail -n 20 "$WORK/server.log" >&2
  exit 1
fi

PROMPT="$(yes 'The quick brown fox jumps over the lazy dog. ' | head -n 200 | tr -d '\n')"
curl --noproxy '*' -s -m 180 -X POST "http://127.0.0.1:$PORT/completion" \
  -H 'Content-Type: application/json' \
  -d "{\"prompt\":\"$PROMPT\",\"n_predict\":4,\"slot_id\":0}" >/dev/null

python3 - "$SOCK" "$SERVER_PID" "$PAGES_MB" <<'PY'
import socket, sys

sock_path, pid, pages_mb = sys.argv[1], sys.argv[2], int(sys.argv[3])
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(sock_path)
f = s.makefile("rw")

def cmd(line):
    f.write(line + "\n")
    f.flush()
    out = [f.readline().rstrip("\n")]
    head = out[0]
    if head.startswith("ok ") and head.split()[1].isdigit():
        out += [f.readline().rstrip("\n") for _ in range(int(head.split()[1]))]
    return out

def smaps():
    d = {}
    with open(f"/proc/{pid}/smaps_rollup") as fh:
        for line in fh:
            k, _, v = line.partition(":")
            if k in ("Rss", "Swap"):
                d[k] = int(v.split()[0])
    return d

listing = cmd("list")
allocs = []
for line in listing[1:]:
    idx, ptr, size = line.split()
    allocs.append((int(idx), int(size)))
    print(f"  tracked allocation {idx}: {int(size) / 1048576:.1f} MiB at {ptr}")
if not allocs:
    print("FAIL: the shim tracked no allocation >= 4 MiB")
    sys.exit(1)

idx, size = max(allocs, key=lambda t: t[1])
target = min(pages_mb * 1024 * 1024, size)
before = smaps()
print(f"before: rss={before['Rss'] // 1024} MiB swap={before['Swap'] // 1024} MiB")
print("pageout:", cmd(f"pageout {idx} 0 {target}")[0])
after = smaps()
d_rss = (after["Rss"] - before["Rss"]) // 1024
d_swap = (after["Swap"] - before["Swap"]) // 1024
print(f"after : rss={after['Rss'] // 1024} MiB swap={after['Swap'] // 1024} MiB")
print(f"delta : rss={d_rss} MiB swap={d_swap} MiB")
if d_swap < (target // 1048576) // 2:
    print("FAIL: pages were not moved to swap")
    sys.exit(1)
print("PASS: the kernel moved the range to swap")
PY
status=$?

echo "--- still serving? ---"
code=$(curl --noproxy '*' -s -m 180 -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/completion" \
  -H 'Content-Type: application/json' -d '{"prompt":"hello there","n_predict":1,"slot_id":0}')
echo "completion after pageout: HTTP $code"
[ "$code" = "200" ] || exit 1

exit "$status"
