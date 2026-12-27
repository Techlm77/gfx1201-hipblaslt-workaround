#!/bin/bash
# Force a full reset of ONE amdgpu card through the driver's debugfs switch (amdgpu_gpu_recover).
#
#   sudo bash gpu_reset.sh            list the amdgpu cards and their PCI addresses, change nothing
#   sudo bash gpu_reset.sh 0000:03:00.0   reset that card
#
# For a gfx1201 card left wedged by the MES hang ("[drm] device wedged, but no recovery needed", the GPU stuck at
# 100 % busy, every new GPU program hanging). On the R9700 tested here this brought the card back without a reboot.
# Everything still running on that card is lost (its VRAM is reset). Save your work first: a forced reset can fail
# and then needs a reboot. Never give the PCI address of the GPU that drives your monitor unless you mean it.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Please run it with sudo."; exit 1; }
mountpoint -q /sys/kernel/debug || mount -t debugfs none /sys/kernel/debug

list() {
  for d in /sys/kernel/debug/dri/*; do
    [ -r "$d/name" ] && grep -q '^amdgpu' "$d/name" && [ -e "$d/amdgpu_gpu_recover" ] || continue
    pci=$(sed -n 's/.*dev=\([0-9a-f:.]*\).*/\1/p' "$d/name")
    echo "  $pci  $(lspci -s "${pci#0000:}" 2>/dev/null | cut -d' ' -f2- || true)"
  done | sort -u
}

if [ $# -eq 0 ]; then
  echo "amdgpu cards (PCI address, name):"; list
  echo "Run again with the PCI address of the wedged card, e.g.: sudo bash $0 0000:03:00.0"
  exit 0
fi
PCI=$1
[[ "$PCI" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$ ]] || { echo "Not a PCI address: $PCI"; exit 2; }
d=""
for x in /sys/kernel/debug/dri/*; do
  [ -r "$x/name" ] && grep -q "dev=$PCI" "$x/name" && [ -e "$x/amdgpu_gpu_recover" ] && { d=$x; break; }
done
[ -n "$d" ] || { echo "No amdgpu card at $PCI. Cards found:"; list; exit 1; }
echo "$(date '+%F %T') full GPU reset of $PCI ($d) ..."
timeout 120 cat "$d/amdgpu_gpu_recover" || echo "(the reset call returned $?)"
echo "$(date '+%F %T') done. Last kernel lines for $PCI:"
journalctl -k --since "-3 min" --no-pager | grep "$PCI" | tail -8
