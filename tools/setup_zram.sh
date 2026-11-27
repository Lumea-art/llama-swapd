#!/usr/bin/env bash
# llama-swapd: provision a dedicated zram device as compressed KV swap storage.
#
# Default mode (--fs): create a zram device, format it ext4 (no journal —
# the device is RAM, a journal only wastes memory) and mount it at
# KVSWAPD_MNT (default /var/cache/kvswapd). Point llama-server's
# --slot-save-path and kvswapd's swap_dir here; slot files then live in
# kernel-compressed RAM with zero extra userspace copies.
#
# --raw: leave the device unformatted for kvswapd's block backend
# (llama-swapd bench-dummy --backend zram, and the V2 block mode).
#
# Usage: sudo tools/setup_zram.sh [SIZE] [ALGO] [--fs|--raw]
#   SIZE  zram disksize (default: 50% of RAM)
#   ALGO  lz4 (default, best throughput) | zstd (better ratio, more CPU)
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "run as root (sudo)" >&2; exit 1; }

MEM_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
SIZE="${1:-$(( MEM_KB / 2 ))}K"
ALGO="${2:-lz4}"
MODE="${3:---fs}"

command -v zramctl >/dev/null 2>&1 || { echo "zramctl (util-linux) required" >&2; exit 1; }
[[ -d /proc/pressure ]] || echo "WARN: /proc/pressure missing — PSI disabled (kernel >= 4.20 required, or boot with psi=enable)" >&2

# Find a free zram device and initialize it. Requires the zram module:
modprobe zram 2>/dev/null || true
DEV=$(zramctl -f -a "$ALGO" -s "$SIZE")
echo "zram device ready: $DEV (size=$SIZE algo=$ALGO)"

if [[ "$MODE" == "--fs" ]]; then
  MNT="${KVSWAPD_MNT:-/var/cache/kvswapd}"
  mkfs.ext4 -q -O ^has_journal -L kvswapd "$DEV"
  mkdir -p "$MNT"
  mount -o noatime "$DEV" "$MNT"
  chmod 1777 "$MNT"
  echo "mounted $DEV at $MNT"
  cat <<EOF

next steps:
  llama-server:  --slot-save-path ${MNT}
  llama-swapd:   --swap-dir ${MNT}   (or set [swap] swap_dir in kvswapd.toml)

note: this mount is lost on reboot; re-run this script or create a systemd
unit / fstab entry to persist it.
EOF
elif [[ "$MODE" == "--raw" ]]; then
  cat <<EOF

raw device ready for kvswapd's block backend:
  llama-swapd bench-dummy --backend zram --zram-device ${DEV}
  (or set [swap] zram_device = "${DEV}" in kvswapd.toml)
EOF
else
  echo "unknown mode: $MODE (use --fs or --raw)" >&2
  exit 1
fi

zramctl "$DEV" || true
