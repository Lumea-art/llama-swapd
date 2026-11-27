#!/usr/bin/env bash
# llama-swapd memory-tuning playbook (see docs/DESIGN.md §5.7).
#
# THP is the main lever: 2 MiB granularity fights precise MADV_DONTNEED
# reclaim (kernel splits huge pages -> mm latency spikes; khugepaged re-collapses
# the zero pages we just dropped). Recommended baseline: THP=madvise, with
# kvswapd managing per-region HUGEPAGE/NOHUGEPAGE.
#
# Usage:
#   tools/tune_memory.sh report                     # inspect + recommend (no root)
#   sudo tools/tune_memory.sh thp madvise|never|always
#   sudo tools/tune_memory.sh zram-algo <dev> <algo> # e.g. /dev/zram0 zstd
set -uo pipefail

THP_SYS=/sys/kernel/mm/transparent_hugepage

sysread() { cat "$1" 2>/dev/null || echo "(unavailable)"; }

cur_thp_mode() {
  # "[always] madvise never" -> prints the bracketed option.
  local line
  line=$(sysread "$THP_SYS/enabled")
  case "$line" in
    *"[always]"*) echo always ;;
    *"[madvise]"*) echo madvise ;;
    *"[never]"*) echo never ;;
    *) echo unknown ;;
  esac
}

report() {
  echo "=== llama-swapd memory-tuning report ==="

  echo
  echo "-- THP (transparent huge pages) --"
  echo "enabled:            $(sysread $THP_SYS/enabled)"
  echo "defrag:             $(sysread $THP_SYS/defrag)"
  echo "khugepaged/scan:    pages_to_scan=$(sysread $THP_SYS/khugepaged/pages_to_scan 2>/dev/null || echo n/a) sleep_ms=$(sysread $THP_SYS/khugepaged/scan_sleep_millisecs 2>/dev/null || echo n/a)"

  echo
  echo "-- zram devices --"
  local found=0
  for d in /sys/block/zram*; do
    [[ -e "$d" ]] || continue
    found=1
    local name disksize algo memlimit used
    name=$(basename "$d")
    disksize=$(sysread "$d/disksize")
    algo=$(sysread "$d/comp_algorithm" | tr ',' '\n' | tr -d ' ' | grep '\[' | head -1)
    algo=${algo:-unknown}
    used=$(sysread "$d/mm_stat" 2>/dev/null | awk '{print "orig="$1"B compr="$2"B"}' || echo n/a)
    printf "%-8s algo=%-6s disksize=%s %s\n" "$name" "$algo" "$disksize" "$used"
  done
  [[ $found -eq 0 ]] && echo "(none — load the zram module or run tools/setup_zram.sh)"

  echo
  echo "-- swap devices (kvswapd needs a DEDICATED zram, not a swapon'd one) --"
  swapon --show 2>/dev/null || echo "(swapon unavailable)"
  swapon --show=NAME --noheadings 2>/dev/null | grep -q zram \
    && echo "NOTE: a zram device is enabled as system swap — never reuse it for kvswapd; create another via setup_zram.sh"

  echo
  echo "-- PSI --"
  if [[ -d /proc/pressure ]]; then
    echo "available: $(sysread /proc/pressure/memory | head -1)"
  else
    echo "MISSING — kernel >= 4.20 required, or boot with psi=enable"
  fi

  echo
  echo "-- recommendations --"
  local mode
  mode=$(cur_thp_mode)
  case "$mode" in
    always)
      echo "* THP=always: 2 MiB granularity works against precise MADV_DONTNEED reclaim."
      echo "  -> sudo $0 thp madvise   (recommended baseline)"
      ;;
    madvise)
      echo "* THP=madvise: good baseline. kvswapd applies per-region HUGEPAGE (hot window)"
      echo "  and NOHUGEPAGE (cold, precise 4 KiB reclaim)."
      ;;
    never)
      echo "* THP=never: most conservative — precise reclaim, no khugepaged interference,"
      echo "  but hot-window TLB benefits are lost. Fine for short contexts."
      ;;
    *)
      echo "* THP state unknown ($mode)."
      ;;
  esac
  echo "* Verify reclaim behavior after any change:"
  echo "    llama-swapd bench-dummy --size-mb 128 --block-mb 8 --thp off --backend file"
  echo "    llama-swapd bench-dummy --size-mb 128 --block-mb 8 --thp on  --backend file"
  echo "* KV compression ratios before choosing zram algo: docs/bench.md §4."
}

apply_thp() {
  local mode="$1"
  case "$mode" in
    always|madvise|never) ;;
    *) echo "usage: $0 thp always|madvise|never" >&2; exit 1 ;;
  esac
  [[ $EUID -eq 0 ]] || { echo "needs root (sudo)" >&2; exit 1; }
  if [[ ! -e $THP_SYS/enabled ]]; then
    echo "THP sysfs not available on this kernel" >&2
    exit 1
  fi
  echo "$mode" > "$THP_SYS/enabled"
  echo "THP enabled -> $(cur_thp_mode)  (defrag=$(sysread $THP_SYS/defrag))"
  echo "hint: for llama-server, protect the hot window with MADV_HUGEPAGE at the"
  echo "      process level instead of flipping the global mode (see DESIGN.md §5.7)."
}

apply_zram_algo() {
  local dev="$1" algo="$2"
  [[ $EUID -eq 0 ]] || { echo "needs root (sudo)" >&2; exit 1; }
  [[ -b "$dev" ]] || { echo "$dev is not a block device" >&2; exit 1; }
  local sysdev
  sysdev=$(basename "$dev")
  # Switching the algorithm is only allowed while disksize is 0 (no data).
  if [[ "$(sysread "/sys/block/$sysdev/disksize")" != "0" ]]; then
    echo "$dev already has disksize=$(sysread /sys/block/$sysdev/disksize) — reset it first:" >&2
    echo "  echo 0 > /sys/block/$sysdev/disksize   (only if nothing lives on it)" >&2
    exit 1
  fi
  echo "$algo" > "/sys/block/$sysdev/comp_algorithm"
  echo "$dev algo -> $(sysread "/sys/block/$sysdev/comp_algorithm" | tr ',' '\n' | tr -d ' ' | grep '\[')"
}

case "${1:-report}" in
  report) report ;;
  thp) apply_thp "${2:-}" ;;
  zram-algo) apply_zram_algo "${2:-}" "${3:-}" ;;
  *)
    cat >&2 <<EOF
usage: $0 report
       $0 thp always|madvise|never
       $0 zram-algo <dev> <algo>
EOF
    exit 1
    ;;
esac
