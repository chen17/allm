#!/usr/bin/env bash
set -uo pipefail

BASE_DIR="$HOME/llama-rpc"

# Safe-to-disable user-0 packages (never touches Settings, SystemUI, Launcher, Shell, USB/MTP, SDHMS thermal)
CANDIDATES=(
  com.android.vending
  com.google.android.gms
  com.google.android.gsf
  com.google.android.googlequicksearchbox
  com.google.android.as
  com.google.android.as.oss
  com.google.android.tts
  com.google.android.feedback
  com.google.android.partnersetup
  com.google.android.onetimeinitializer
  com.google.android.apps.turbo
  com.google.android.apps.wellbeing
  com.google.android.youtube
  com.google.android.apps.photos
  com.google.android.apps.maps
  com.google.android.gm
  com.android.chrome
  com.samsung.android.smartsuggestions
  com.samsung.android.rubin.app
  com.samsung.android.app.spage
  com.samsung.android.scloud
  com.samsung.android.scpm
  com.samsung.cmh
  com.samsung.storyservice
  com.sec.android.gallery3d
  com.samsung.android.spay
  com.samsung.android.samsungpass
  com.samsung.android.samsungpassautofill
  com.samsung.android.authfw
  com.samsung.android.app.sreminder
  com.samsung.android.app.aodservice
  com.samsung.android.offline.languagemodel.chn
  com.samsung.android.offline.languagemodel
  com.samsung.android.aicore.chn.model.llm
  com.samsung.android.scs
  com.samsung.android.vexfwk.service
  com.samsung.android.app.interpreter
  com.samsung.android.intellivoiceservice
  com.samsung.android.smartmeeting
  com.samsung.android.subtitles
  com.samsung.android.imagepp
  com.samsung.android.callassistant
  com.samsung.android.game.gos
  com.samsung.android.game.gametools
  com.samsung.android.game.gamehome
  com.sec.android.daemonapp
  com.sec.android.diagmonagent
  com.osp.app.signin
  com.samsung.android.honeyboard
  com.sohu.inputmethod.sogou.samsung
  com.samsung.android.bixby.agent
  com.samsung.android.bixby.wakeup
  com.samsung.android.visionintelligence
  com.samsung.android.bixbyvision.framework
  com.samsung.android.arzone
  com.samsung.android.aremoji
  com.samsung.android.mobileservice
  com.samsung.android.mdx
  com.samsung.android.mdx.kit
  com.samsung.android.allshare.service.mediashare
  com.samsung.android.smartmirroring
  com.samsung.android.beaconmanager
  com.samsung.android.knox.analytics.uploader
  com.samsung.android.aircommandmanager
  com.samsung.android.service.aircommand
  com.samsung.android.oneconnect
  com.samsung.android.app.notes
  com.samsung.android.app.contacts
  com.samsung.android.messaging
  com.sec.android.app.samsungapps
  com.samsung.android.app.watchmanagerstub
  com.samsung.android.app.tips
  com.samsung.android.app.routines
  com.samsung.android.app.sharelive
  com.samsung.android.aware.service
  com.samsung.android.mcfds
  com.samsung.android.mcfserver
  com.samsung.android.fmm
  com.samsung.android.forest
  com.samsung.android.kidsinstaller
  com.samsung.android.app.cocktailbarservice
  com.samsung.android.app.dressroom
  com.samsung.android.dynamiclock
  com.samsung.android.themestore
  com.samsung.android.themecenter
  com.samsung.android.mateagent
  com.samsung.android.privateshare
  com.samsung.android.calendar
  com.sec.android.app.clockpackage
  com.sec.android.app.sbrowser
  com.samsung.faceservice
  com.samsung.mediasearch
  com.samsung.petservice
  com.samsung.android.kmxservice
  com.samsung.android.sm_cn
  com.samsung.android.lool
  com.microsoft.appmanager
  com.microsoft.skydrive
  com.facebook.katana
  com.facebook.services
  com.facebook.system
  com.facebook.appmanager
  com.samsung.android.dkey
  com.samsung.android.carkey
  com.samsung.android.net.wifi.wifiguider
  com.samsung.accessory.budsunitemgr
  com.samsung.android.networkdiagnostic
  com.samsung.android.dqagent
  com.google.android.apps.youtube.music
  com.google.android.videos
  com.google.android.apps.tachyon
  com.vivo.browser
  com.vivo.email
  com.vivo.tips
  com.vivo.appstore
  com.bbk.appstore
  com.vivo.game
  com.vivo.music
  com.android.bbkmusic
  com.vivo.video
  com.vivo.weather
)

TARGETS=("$@")
if [ "${#TARGETS[@]}" -eq 0 ]; then
  mapfile -t TARGETS < <(adb devices | awk 'NR>1 && $2=="device" {print $1}')
fi

for dev in "${TARGETS[@]}"; do
  if ! timeout 4 adb -s "$dev" shell "echo ok" >/dev/null 2>&1; then
    echo "[opt] Skipping unreachable device: $dev"
    continue
  fi
  echo "=== Optimizing $dev ==="
  local_log="$BASE_DIR/disabled-packages-${dev}.txt"
  touch "$local_log"

  enabled_pkgs=$(adb -s "$dev" shell "pm list packages -e" 2>/dev/null | tr -d '\r' | sed 's/^package://')

  disabled_count=0
  uninstalled_count=0
  for pkg in "${CANDIDATES[@]}"; do
    if printf "%s\n" "$enabled_pkgs" | grep -qx "$pkg"; then
      out=$(adb -s "$dev" shell "pm disable-user --user 0 $pkg 2>&1" 2>&1 | tr -d '\r' || true)
      if echo "$out" | grep -qi "new state: disabled"; then
        adb -s "$dev" shell "am force-stop $pkg" >/dev/null 2>&1 || true
        grep -qx "disable:$pkg" "$local_log" 2>/dev/null || echo "disable:$pkg" >> "$local_log"
        disabled_count=$((disabled_count + 1))
      else
        out2=$(adb -s "$dev" shell "pm uninstall -k --user 0 $pkg 2>&1" 2>&1 | tr -d '\r' || true)
        if echo "$out2" | grep -qi "Success"; then
          adb -s "$dev" shell "am force-stop $pkg" >/dev/null 2>&1 || true
          grep -qx "uninstall:$pkg" "$local_log" 2>/dev/null || echo "uninstall:$pkg" >> "$local_log"
          uninstalled_count=$((uninstalled_count + 1))
        fi
      fi
    fi
  done

  brand=$(adb -s "$dev" shell "getprop ro.product.brand" 2>/dev/null | tr -d '\r')
  vivo_stayon=""
  if [ "${brand,,}" = "vivo" ]; then
    vivo_stayon="svc power stayon usb 2>/dev/null || true; settings put system screen_brightness_mode 0 2>/dev/null || true; settings put system screen_brightness 1 2>/dev/null || true; input keyevent 224 2>/dev/null || true"
  fi

  adb -s "$dev" shell "
    svc bluetooth disable 2>/dev/null || true
    svc nfc disable 2>/dev/null || true
    svc wifi disable 2>/dev/null || true
    cmd location set-location-enabled false 2>/dev/null || true
    device_config put activity_manager max_phantom_processes 2147483647 2>/dev/null || true
    settings put global settings_enable_monitor_phantom_procs false 2>/dev/null || true
    settings put global window_animation_scale 0 2>/dev/null || true
    settings put global transition_animation_scale 0 2>/dev/null || true
    settings put global animator_duration_scale 0 2>/dev/null || true
    settings put global sem_enhanced_cpu_responsiveness 1 2>/dev/null || true
    settings put global restricted_device_performance \"0, 0\" 2>/dev/null || true
    settings put global ram_expand_size 0 2>/dev/null || true
    settings put system aod_mode 0 2>/dev/null || true
    $vivo_stayon
    am kill-all 2>/dev/null || true
  " >/dev/null 2>&1 || true

  sleep 2
  echo "[opt] $dev: disabled=$disabled_count, user0-uninstalled=$uninstalled_count (saved to $local_log)"
  adb -s "$dev" shell "cat /proc/meminfo | grep -E \"MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree\""
  echo "--- Remaining top 15 RSS on $dev ---"
  adb -s "$dev" shell "ps -A -o RSS,USER,NAME --sort=-rss 2>/dev/null | head -n 16"
done
