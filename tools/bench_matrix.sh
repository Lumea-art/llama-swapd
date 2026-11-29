#!/usr/bin/env bash
# Control matrix: is swapping worth it, and does the engine already solve it?
#
# tools/bench.sh measures one server that is already running. That cannot answer
# the two questions a reviewer asks first:
#
#   1. how much does returning to a cold conversation cost *without* the daemon
#      (the "today on device" baseline), and
#   2. does simply lowering KV precision -- llama.cpp's own -ctk/-ctv -- deliver
#      the same thing, without any swap at all?
#
# This script owns the llama-server lifecycle so it can restart the server once
# per arm. Every arm runs the identical six-step protocol from bench.sh:
#
#   prime -> save -> erase -> cold re-prefill -> restore -> warm request
#
# so the columns are directly comparable. See docs/PAPER_NOTES.md for why the
# quantization arm is mandatory context for any swap number we publish.
#
# Usage:
#   MODEL=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf tools/bench_matrix.sh
#   MODEL=... QUANT_ARMS="none q8_0" SLOT_DIR=/var/cache/kvswapd tools/bench_matrix.sh
#   tools/bench_matrix.sh --dry-run          # print the plan, launch nothing
#
# Env:
#   MODEL           required unless --dry-run (GGUF path)
#   LLAMA_SERVER    default: llama-server
#   CTX             default: 8192
#   PORT            default: 18080
#   PARAS           prompt length, in 44-char sentences (default 80)
#   N_PREDICT       default: 8
#   SLOT_DIR        default: a fresh temp dir (point it at a zram mount to make
#                   the storage tier the compressed one)
#   QUANT_ARMS      default: "none q8_0 q4_0" (none = server defaults)
#   EXTRA_SERVER_FLAGS  extra llama-server flags, e.g. "-t 2" to emulate a
#                   weaker device without editing this script
#   REPEATS         how many times to run the protocol per arm, median reported
#                   (default 1; use 3+ on a machine that is not quiet)
#   OUT             default: docs/bench-matrix.csv ("-" prints to stdout only)
set -uo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
MODEL="${MODEL:-}"
CTX="${CTX:-8192}"
PORT="${PORT:-18080}"
PARAS="${PARAS:-80}"
N_PREDICT="${N_PREDICT:-8}"
QUANT_ARMS="${QUANT_ARMS:-none q8_0 q4_0}"
EXTRA_SERVER_FLAGS="${EXTRA_SERVER_FLAGS:-}"
REPEATS="${REPEATS:-1}"
OUT="${OUT:-docs/bench-matrix.csv}"
BASE="http://127.0.0.1:${PORT}"
SLOT=0

if [[ -z "${MODEL}" && "${DRY_RUN}" -eq 0 ]]; then
  echo "MODEL is required (a GGUF path). Try --dry-run to see the plan." >&2
  exit 2
fi

CREATED_SLOT_DIR=0
if [[ -z "${SLOT_DIR:-}" ]]; then
  SLOT_DIR="$(mktemp -d -t kvswapd-bench-XXXXXX)"
  CREATED_SLOT_DIR=1
fi
mkdir -p "${SLOT_DIR}"

SERVER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null
    wait "${SERVER_PID}" 2>/dev/null
  fi
  if [[ "${CREATED_SLOT_DIR}" -eq 1 ]]; then rm -rf "${SLOT_DIR}"; fi
}
trap cleanup EXIT INT TERM

PROMPT="$(yes 'The quick brown fox jumps over the lazy dog. ' | head -n "${PARAS}" | tr -d '\n')"

server_flags() { # kv_type -> extra llama-server flags
  local kv="$1"
  if [[ "${kv}" == "none" ]]; then return 0; fi
  printf '%s\n' -ctk "${kv}" -ctv "${kv}"
}

start_server() { # kv_type
  local kv="$1" flags
  mapfile -t flags < <(server_flags "${kv}")
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "  ${LLAMA_SERVER} -m ${MODEL:-<model>} -c ${CTX} -np 1 --port ${PORT} --slot-save-path ${SLOT_DIR} ${flags[*]:-}" >&2
    return 0
  fi
  "${LLAMA_SERVER}" -m "${MODEL}" -c "${CTX}" -np 1 --port "${PORT}" \
      --slot-save-path "${SLOT_DIR}" ${flags[@]+"${flags[@]}"} ${EXTRA_SERVER_FLAGS} \
      >"${SLOT_DIR}/server-${kv}.log" 2>&1 &
  SERVER_PID=$!
  local i
  for i in $(seq 1 600); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "llama-server exited during startup; see ${SLOT_DIR}/server-${kv}.log" >&2
      tail -n 20 "${SLOT_DIR}/server-${kv}.log" >&2
      return 1
    fi
    if curl --noproxy '*' --max-time 2 -sf "${BASE}/health" >/dev/null 2>&1; then return 0; fi
    sleep 0.5
  done
  echo "llama-server did not become healthy in 300s" >&2
  return 1
}

stop_server() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null
    wait "${SERVER_PID}" 2>/dev/null
  fi
  SERVER_PID=""
}

post() { # path json -> time_total seconds on stdout
  local path="$1" body="$2" out t
  out=$(mktemp)
  t=$(curl --noproxy '*' -s -o "${out}" -w '%{time_total}' -X POST "${BASE}${path}" \
        -H 'Content-Type: application/json' -d "${body}")
  if [ ! -s "${out}" ] || grep -q '"error"' "${out}"; then
    echo "WARN: unexpected reply from ${path}" >&2
    head -c 300 "${out}" >&2; echo >&2
  fi
  rm -f "${out}"
  printf '%s' "${t}"
}

peak_rss_mb() { # pid -> VmHWM in MiB
  local pid="$1" kb
  kb=$(awk '/VmHWM/ {print $2}' "/proc/${pid}/status" 2>/dev/null || echo 0)
  awk -v k="${kb:-0}" 'BEGIN { printf "%.0f", k/1024 }'
}

median_of() { # column-number file [printf-format] -> median of a numeric column
  local col="$1" file="$2" fmt="${3:-%.6f}"
  cut -d, -f"${col}" "${file}" | sort -n | awk -v fmt="${fmt}" '
    { v[NR] = $1 }
    END {
      if (NR == 0) { print ""; exit }
      if (NR % 2) printf fmt, v[(NR + 1) / 2]
      else printf fmt, (v[NR / 2] + v[NR / 2 + 1]) / 2
    }'
}

run_arm_once() { # kv_type -> csv row on stdout (server already running)
  local kv="$1" body t_prefill t_save t_reprefill t_restore t_warm kv_bytes kv_mb rss speedup
  body="{\"prompt\": \"${PROMPT}\", \"n_predict\": ${N_PREDICT}, \"slot_id\": ${SLOT}}"

  t_prefill=$(post "/completion" "${body}")

  t_save=$(post "/slots/${SLOT}?action=save" "{\"filename\": \"bench-${kv}.kv\"}")
  kv_bytes=$(stat -c %s "${SLOT_DIR}/bench-${kv}.kv" 2>/dev/null || echo 0)
  kv_mb=$(awk -v b="${kv_bytes}" 'BEGIN { printf "%.1f", b/1048576 }')

  post "/slots/${SLOT}?action=erase" "{}" >/dev/null
  t_reprefill=$(post "/completion" "${body}")

  t_restore=$(post "/slots/${SLOT}?action=restore" "{\"filename\": \"bench-${kv}.kv\"}")
  t_warm=$(post "/completion" "${body}")

  rss=$(peak_rss_mb "${SERVER_PID}")
  speedup=$(awk -v a="${t_reprefill}" -v b="${t_restore}" -v c="${t_warm}" \
    'BEGIN { d=b+c; if (d > 0) printf "%.2f", a/d; else printf "n/a" }')

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "${kv}" "${CTX}" "${#PROMPT}" "${t_prefill}" "${kv_mb}" "${t_save}" \
    "${t_reprefill}" "${t_restore}" "${t_warm}" "${speedup}" "${rss}"
}

run_arm() { # kv_type -> median csv row over REPEATS runs
  local kv="$1" r rows
  start_server "${kv}" || return 1
  sleep 1
  rows=$(mktemp)
  for r in $(seq 1 "${REPEATS}"); do
    # Every repeat must start from a cold slot, otherwise the prime request
    # reuses the previous run's KV and "prefill" measures nothing.
    post "/slots/${SLOT}?action=erase" "{}" >/dev/null
    run_arm_once "${kv}" >> "${rows}"
  done
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "${kv}" "${CTX}" "${#PROMPT}" \
    "$(median_of 4 "${rows}")" "$(median_of 5 "${rows}" %.1f)" "$(median_of 6 "${rows}")" \
    "$(median_of 7 "${rows}")" "$(median_of 8 "${rows}")" "$(median_of 9 "${rows}")" \
    "$(median_of 10 "${rows}" %.2f)" "$(median_of 11 "${rows}" %.0f)"
  rm -f "${rows}"
  stop_server
}

HEADER="kv_type,ctx,prompt_chars,prefill_s,kv_file_mb,save_s,reprefill_s,restore_s,warm_s,speedup,rss_peak_mb"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "=== bench_matrix plan (dry run) ==="
  echo "server=${BASE} ctx=${CTX} prompt_chars=${#PROMPT} slot_dir=${SLOT_DIR}"
  echo "arms: ${QUANT_ARMS}"
  for kv in ${QUANT_ARMS}; do
    echo "arm ${kv}:"
    start_server "${kv}"
  done
  echo "csv header: ${HEADER}"
  exit 0
fi

echo "=== llama-swapd control matrix ==="
echo "server=${LLAMA_SERVER} model=${MODEL} ctx=${CTX} slot_dir=${SLOT_DIR}"
echo "prompt_chars=${#PROMPT} n_predict=${N_PREDICT} arms: ${QUANT_ARMS}"

ROWS_FILE="$(mktemp)"
printf '%s\n' "${HEADER}" > "${ROWS_FILE}"

for kv in ${QUANT_ARMS}; do
  printf 'arm %-6s ... ' "${kv}" >&2
  if row=$(run_arm "${kv}"); then
    printf '%s\n' "${row}" >> "${ROWS_FILE}"
    printf 'ok  %s\n' "${row}" >&2
  else
    printf 'FAILED (see %s/server-%s.log)\n' "${SLOT_DIR}" "${kv}" >&2
  fi
done

echo
if command -v column >/dev/null 2>&1; then column -t -s, "${ROWS_FILE}"; else cat "${ROWS_FILE}"; fi
echo
awk -F, 'NR > 1 && $10 != "n/a" {
  printf "arm %-6s: returning to a cold conversation costs %.3fs with swap vs %.3fs without (%.2fx)\n", $1, $8 + $9, $7, $10
}' "${ROWS_FILE}"

if [[ "${OUT}" == "-" ]]; then
  exit 0
fi
if mkdir -p "$(dirname "${OUT}")" 2>/dev/null; then
  cat "${ROWS_FILE}" > "${OUT}"
  echo
  echo "wrote ${OUT}"
else
  echo "could not write ${OUT}; rows follow" >&2
  cat "${ROWS_FILE}"
fi
rm -f "${ROWS_FILE}"
