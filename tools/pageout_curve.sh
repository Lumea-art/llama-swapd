#!/usr/bin/env bash
# Eviction-ratio curve for the V2a shim: page out N% of the KV cache, then time
# the same request again. The delta is the fault-in cost.
#
# Requires: llama-server, a GGUF, the shim built (cargo build --release -p
# kvshim), and swap configured (MADV_PAGEOUT needs somewhere to put pages).
#
# Usage:
#   MODEL=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf tools/pageout_curve.sh
# Env: LLAMA_SERVER, MODEL, CTX, PORT, FRACTIONS (default "0 25 50 75 100"),
#      THP (optional: always|never; needs root, restored on exit)
set -uo pipefail

LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
MODEL="${MODEL:?MODEL (a GGUF path) is required}"
CTX="${CTX:-8192}"
PORT="${PORT:-18096}"
FRACTIONS="${FRACTIONS:-0 25 50 75 100}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SHIM="$ROOT/target/release/libkvshim.so"
[ -f "$SHIM" ] || { echo "build the shim first: cargo build --release -p kvshim" >&2; exit 2; }
awk '/^SwapTotal:/ { if ($2 > 0) ok=1 } END { exit !ok }' /proc/meminfo || {
  echo "no swap configured; MADV_PAGEOUT needs somewhere to put pages" >&2; exit 2; }

ORIG_THP=""
if [ -n "${THP:-}" ]; then
  ORIG_THP=$(sed -E 's/.*\[(.*)\].*/\1/' /sys/kernel/mm/transparent_hugepage/enabled)
  echo "$THP" | sudo -n tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null || {
    echo "THP=$THP needs root (sudo -n)" >&2; exit 2; }
  trap 'echo "$ORIG_THP" | sudo -n tee /sys/kernel/mm/transparent_hugepage/enabled >/dev/null 2>&1' EXIT
fi

WORK="$(mktemp -d -t kvcurve-XXXXXX)"
cleanup() { [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null; rm -rf "$WORK" "${SOCK:-}"; }
trap cleanup EXIT

echo "fraction,kv_mib,paged_mib,warm_ms,after_ms,delta_ms,rss_delta_mib,swap_delta_mib"
for frac in $FRACTIONS; do
  SOCK="$WORK/kvshim-$frac.sock"
  rm -rf "$WORK"/*.kv
  LD_PRELOAD="$SHIM" KVSHIM_SOCK="$SOCK" "$LLAMA_SERVER" \
    -m "$MODEL" -c "$CTX" -np 1 -t 4 --port "$PORT" --slot-save-path "$WORK" \
    > "$WORK/server-$frac.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    curl --noproxy '*' -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    sleep 1
  done

  python3 - "$SOCK" "$SERVER_PID" "$frac" "$PORT" <<'PY'
import json, socket, sys, time, urllib.request

sock, pid, frac, port = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]

class NoProxy(urllib.request.ProxyHandler):
    def __init__(self):
        super().__init__({})

opener = urllib.request.build_opener(NoProxy())
prompt = ("The quick brown fox jumps over the lazy dog. " * 200)[:9000]

def post(path, body):
    t = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}" + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener.open(req, timeout=300).read()
    return (time.perf_counter() - t) * 1000

def smaps():
    out = {}
    with open(f"/proc/{pid}/smaps_rollup") as fh:
        for line in fh:
            key, _, value = line.partition(":")
            if key in ("Rss", "Swap"):
                out[key] = int(value.split()[0])
    return out

post("/completion", {"prompt": prompt, "n_predict": 4, "slot_id": 0})
warm = post("/completion", {"prompt": prompt, "n_predict": 4, "slot_id": 0})

s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(sock)
f = s.makefile("rw")

def cmd(line):
    f.write(line + "\n")
    f.flush()
    head = f.readline().rstrip("\n")
    count = int(head.split()[1]) if head.startswith("ok ") and head.split()[1].isdigit() else 0
    return [head] + [f.readline().rstrip("\n") for _ in range(count)]

allocations = sorted(
    ((int(i), int(size)) for i, _ptr, size in (line.split() for line in cmd("list")[1:])),
    key=lambda t: -t[1],
)
if not allocations:
    print("NO_TRACKED_ALLOCATIONS", file=sys.stderr)
    sys.exit(1)
idx, size = allocations[0]
paged = size * frac // 100

before = smaps()
if paged > 0:
    cmd(f"pageout {idx} 0 {paged}")
after = smaps()
warm_after = post("/completion", {"prompt": prompt, "n_predict": 4, "slot_id": 0})

print(
    f"{frac},{size / 1048576:.0f},{paged / 1048576:.0f},{warm:.0f},"
    f"{warm_after:.0f},{warm_after - warm:.0f},"
    f"{(after['Rss'] - before['Rss']) // 1024},{(after['Swap'] - before['Swap']) // 1024}"
)
PY

  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
  rm -f "$SOCK"
done
