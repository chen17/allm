#!/usr/bin/env bash
set -uo pipefail
BASE_DIR="$HOME/llama-rpc"
dev="${1:?Usage: $0 <adb-serial>}"
log="$BASE_DIR/disabled-packages-${dev}.txt"
[ -f "$log" ] || { echo "No restore log found at $log"; exit 1; }
while IFS= read -r line; do
  [ -n "$line" ] || continue
  action="${line%%:*}"
  pkg="${line#*:}"
  if [ "$action" = "uninstall" ]; then
    adb -s "$dev" shell "cmd package install-existing $pkg" >/dev/null 2>&1 || true
  else
    adb -s "$dev" shell "pm enable $pkg" >/dev/null 2>&1 || true
  fi
done < "$log"
adb -s "$dev" shell "svc wifi enable 2>/dev/null || true; svc bluetooth enable 2>/dev/null || true; svc nfc enable 2>/dev/null || true; svc power stayon false 2>/dev/null || true; settings put system screen_brightness_mode 1 2>/dev/null || true; settings put global sem_enhanced_cpu_responsiveness 0 2>/dev/null || true; settings put global ram_expand_size 4096 2>/dev/null || true"
echo "[restore] Restored packages from $log on $dev"
