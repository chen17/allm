#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$HOME/llama-rpc"
HOST_DIR="$BASE_DIR/host"
BUNDLE_DIR="$BASE_DIR/phone-bundle-vk"
SNAPDRAGON_BUNDLE_DIR="$BASE_DIR/phone-bundle-snapdragon"
MODELS_DIR="${MODELS_DIR:-$BASE_DIR/models}"
PRESET_FILE="$BASE_DIR/models-preset.ini"
SERVER_LOG="$BASE_DIR/server.log"
PROXY_LOG="$BASE_DIR/proxy.log"
DASH_LOG="$BASE_DIR/dashboard.log"
DASH_PORT="${DASH_PORT:-11500}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-11434}"
BACKEND_PORT="${BACKEND_PORT:-11435}"
CTX_SIZE="${CTX_SIZE:-131072}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
CHECKPOINT_MIN_STEP="${CHECKPOINT_MIN_STEP:-2048}"
CTX_CHECKPOINTS="${CTX_CHECKPOINTS:-32}"
PROMPT_CACHE_DIR="${PROMPT_CACHE_DIR:-$BASE_DIR/prompt-cache}"
CACHE_RAM_35B_MIB="${CACHE_RAM_35B_MIB:-24576}"
CACHE_RAM_FAST_MIB="${CACHE_RAM_FAST_MIB:-4096}"
CACHE_DISK_MAX_MIB="${CACHE_DISK_MAX_MIB:-65536}"
CACHE_DISK_MIN_TOKENS="${CACHE_DISK_MIN_TOKENS:-512}"
# Agentic ngram-mod copy lookup: enabled by default on pure-Transformer models (0-byte KV pointer rollback);
# disabled by default on hybrid Gated DeltaNet recurrent models where speculative rollback snapshots ~60 MiB over USB.
ENABLE_AGENTIC_LOOKUP="${ENABLE_AGENTIC_LOOKUP:-1}"
ENABLE_RECURRENT_LOOKUP="${ENABLE_RECURRENT_LOOKUP:-0}"
LOOKUP_N_MATCH="${LOOKUP_N_MATCH:-16}"
LOOKUP_N_MIN="${LOOKUP_N_MIN:-3}"
LOOKUP_N_MAX="${LOOKUP_N_MAX:-12}"
UFS_KEEPWARM_MS="${UFS_KEEPWARM_MS:-0}"
# Zero-copy pipelined SET_TENSOR (0) overlaps USB 3.2 DMA ahead of graph_compute (11.79 vs 10.28 tok/s);
# set RPC_BATCH_COALESCE=1 only on high-RTT Wi-Fi / WAN TCP links.
RPC_BATCH_COALESCE="${RPC_BATCH_COALESCE:-0}"
# Default flagship 35B to KleidiAI I8MM Q4_0 when present (14.50 avg / 14.88 peak tok/s, 50.5s UFS load, bit-exact code SHA);
# set PREFER_35B_Q4_0=0 to preload UD-Q4_K_XL instead.
PREFER_35B_Q4_0="${PREFER_35B_Q4_0:-1}"
LLAMA_TIMEOUT="${LLAMA_TIMEOUT:-14400}"
RPC_DEVICE="${RPC_DEVICE:-CPU}"
RPC_THREADS="${RPC_THREADS:-auto}"
REASONING="${REASONING:-off}"
REASONING_PRESERVE="${REASONING_PRESERVE:-false}"
REASONING_BUDGET="${REASONING_BUDGET:-1024}"
PRELOAD_MODELS="${PRELOAD_MODELS:-1}"
MODELS_MAX="${MODELS_MAX:-auto}"
# Minimum free physical RAM (MiB) to preserve on every Android device (avoids zram/kswapd thrashing)
MIN_FREE_AVAIL_MIB="${MIN_FREE_AVAIL_MIB:-1800}"
if [ "$RPC_DEVICE" = "Vulkan0" ]; then
  FIT_TARGET="${FIT_TARGET:-8200}"
else
  FIT_TARGET="${FIT_TARGET:-3800}"
fi
# Port 25052 avoids both Linux ip_local_port_range (32768-60999) and vendor ip_local_reserved_ports (e.g. Vivo IMS 50010-50061)
BASE_RPC_PORT="${BASE_RPC_PORT:-25052}"
USE_RNDIS="${USE_RNDIS:-1}"
REMOTE_DIR="/data/local/tmp/llama-rpc-vk"

stop_all() {
  adb start-server </dev/null >/dev/null 2>&1 || true
  echo "[cluster] Stopping dashboard, ollama-proxy and llama-server..."
  if systemctl --user cat allm-dashboard.service >/dev/null 2>&1; then
    systemctl --user stop allm-dashboard.service 2>/dev/null || true
  fi
  pkill -f "[d]ashboard\.py" 2>/dev/null || true
  pkill -f "[o]llama-proxy\.py" 2>/dev/null || true
  pkill -x llama-server 2>/dev/null || true
  sleep 1
  for dev in $(adb devices | awk 'NR>1 && $2=="device" {print $1}'); do
    if timeout 3 adb -s "$dev" shell "echo ok" >/dev/null 2>&1; then
      echo "[cluster] Stopping ggml-rpc-server on $dev..."
      adb -s "$dev" shell "pkill -f '[g]gml-rpc-server' 2>/dev/null || true" >/dev/null 2>&1 || true
    fi
  done
  adb forward --remove-all 2>/dev/null || true
}

host_has_usb_lock() {
  ps -eo stat,comm 2>/dev/null | grep -qE '^D.*(usb_hub|ipv6_addrconf)'
}

host_primary_ip() {
  local ip=""
  if [ -r /proc/net/fib_trie ]; then
    ip=$(awk '/\|-- / { cand=$2 } /32 host LOCAL/ && cand !~ /^127\./ && cand !~ /^10\./ && cand != "" { print cand; exit }' /proc/net/fib_trie 2>/dev/null || true)
  fi
  echo "${ip:-127.0.0.1}"
}

port_is_listening() {
  local hex_port
  hex_port=$(printf '%04X' "$1")
  awk -v p=":${hex_port}$" 'NR>1 && $4=="0A" && $2 ~ p { found=1; exit } END { exit !found }' /proc/net/tcp /proc/net/tcp6 2>/dev/null
}

ensure_rndis_ip() {
  local dev="$1"
  local ipaddr
  ipaddr=$(timeout 3 adb -s "$dev" shell "ip -4 -o addr show 2>/dev/null | awk '\$2 ~ /^(rndis|usb|ncm)[0-9]*\$/ {split(\$4,a,\"/\"); print a[1]; exit}'" 2>/dev/null | tr -d '\r' || true)
  if [ -z "$ipaddr" ] && [ "$USE_RNDIS" = "1" ]; then
    if host_has_usb_lock; then
      echo "[cluster] WARN: Kernel usb_hub_wq/rtnl lock detected; skipping USB RNDIS re-enum on $dev (using adb forward fallback)." >&2
      return 0
    fi
    echo "[cluster] Enabling USB RNDIS Ethernet on $dev..." >&2
    timeout 4 adb -s "$dev" shell "svc usb setFunctions rndis" >/dev/null 2>&1 || true
    for _ in $(seq 1 12); do
      sleep 1
      ipaddr=$(timeout 3 adb -s "$dev" shell "ip -4 -o addr show 2>/dev/null | awk '\$2 ~ /^(rndis|usb|ncm)[0-9]*\$/ {split(\$4,a,\"/\"); print a[1]; exit}'" 2>/dev/null | tr -d '\r' || true)
      if [ -n "$ipaddr" ] && ping -c 1 -W 1 "$ipaddr" >/dev/null 2>&1; then
        break
      fi
    done
  fi
  if [ -n "$ipaddr" ] && ping -c 1 -W 1 "$ipaddr" >/dev/null 2>&1; then
    echo "$ipaddr"
  fi
}

# 2.35 GHz threshold cleanly separates out-of-order big/Prime cores from in-order A520/A510/A55 little cores
# (e.g. SM8650 A520 @ 2.27 GHz -> excluded, leaving 6 big/Prime cores; SM8750/MT6991Z -> 8; SM8550 -> 5; SM8250 -> 4).
count_big_cores() {
  local dev="$1"
  local big
  big=$(adb -s "$dev" shell '
    n=0
    for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq; do
      [ -r "$f" ] || continue
      v=$(cat "$f" 2>/dev/null || echo 0)
      [ "$v" -gt 2350000 ] && n=$((n + 1))
    done
    echo "$n"
  ' </dev/null 2>/dev/null | tr -d '\r' || true)
  echo "${big:-0}"
}

detect_threads() {
  local dev="$1"
  if [ "$RPC_THREADS" != "auto" ]; then
    echo "$RPC_THREADS"
    return
  fi
  local big
  big=$(count_big_cores "$dev")
  if [ -z "$big" ] || [ "$big" -le 0 ] || [ "$big" -gt 6 ]; then
    echo 6
  else
    echo "$big"
  fi
}

# Score host USB/PCIe topology for an ADB device (prefers CPU/chipset-direct 10G/20G USB 3.2 root hubs
# over add-in cards behind multi-hop PCIe Gen2 switches or USB 2.0 ports).
host_usb_topology_score() {
  local dev="$1"
  local usb_tag bus_port bus_num dev_spd=480 root_spd=480 pci_hops=2
  usb_tag=$(adb devices -l 2>/dev/null | awk -v d="$dev" '$1==d {for (i=1;i<=NF;i++) if ($i ~ /^usb:/) {sub(/^usb:/,"",$i); print $i; exit}}')
  if [ -n "$usb_tag" ]; then
    bus_port="$usb_tag"
    bus_num="${bus_port%%-*}"
    if [ -r "/sys/bus/usb/devices/${bus_port}/speed" ]; then
      dev_spd=$(cat "/sys/bus/usb/devices/${bus_port}/speed" 2>/dev/null || echo 480)
    fi
    if [ -r "/sys/bus/usb/devices/usb${bus_num}/speed" ]; then
      root_spd=$(cat "/sys/bus/usb/devices/usb${bus_num}/speed" 2>/dev/null || echo "$dev_spd")
    fi
    if [ -e "/sys/bus/usb/devices/usb${bus_num}" ]; then
      local realp
      realp=$(readlink -f "/sys/bus/usb/devices/usb${bus_num}" 2>/dev/null || true)
      if [ -n "$realp" ]; then
        pci_hops=$(echo "$realp" | grep -oE '/0000:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]' | wc -l)
      fi
    fi
  fi
  local score=$(( root_spd + dev_spd - pci_hops * 2000 ))
  [ "$score" -lt 0 ] && score=0
  echo "$score"
}

# Rank heterogeneous Android devices by (RAM_tier_GiB, SoC_Compute_BW_Score, Host_USB32_Topology_Score, MemTotal_MiB)
# so flagship native-USB3.2 nodes always lead RPC0..RPC1, and higher-bandwidth SoCs (e.g. ARMv9.2 I8MM) rank ahead
# of slower SoCs within the same RAM tier.
rank_heterogeneous_devices() {
  local dev usb_score hw mem_kb i8mm max_khz sum_big_mhz mem_mib ram_tier bw_score
  for dev in "$@"; do
    if timeout 4 adb -s "$dev" shell "echo ok" </dev/null >/dev/null 2>&1; then
      usb_score=$(host_usb_topology_score "$dev")
      hw=$(adb -s "$dev" shell '
        mem=$(awk "/^MemTotal:/ {print \$2}" /proc/meminfo 2>/dev/null || echo 0)
        i8=0
        grep -qwi i8mm /proc/cpuinfo 2>/dev/null && i8=1
        maxf=0
        sumb=0
        for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq; do
          [ -r "$f" ] || continue
          v=$(cat "$f" 2>/dev/null || echo 0)
          [ "$v" -gt "$maxf" ] && maxf="$v"
          [ "$v" -gt 2350000 ] && sumb=$((sumb + v / 1000))
        done
        printf "%s %s %s %s\n" "${mem:-0}" "$i8" "$maxf" "$sumb"
      ' </dev/null 2>/dev/null | tr -d '\r' || echo "0 0 0 0")
      read -r mem_kb i8mm max_khz sum_big_mhz <<< "$hw"
      mem_mib=$(( ${mem_kb:-0} / 1024 ))
      ram_tier=$(( (mem_mib + 1024) / 2048 * 2 ))
      bw_score=$(( (${max_khz:-0} / 1000) * (100 + 35 * ${i8mm:-0}) / 100 + (${sum_big_mhz:-0} / 10) ))
      printf "%04d %06d %06d %06d %s\n" "$ram_tier" "$bw_score" "${usb_score:-0}" "$mem_mib" "$dev"
    fi
  done | sort -rn | awk '{print $5}'
}

calc_device_fit_target() {
  local dev="$1"
  if [ "$RPC_DEVICE" = "Vulkan0" ]; then
    echo "$FIT_TARGET"
    return
  fi
  local stats
  # Compute true non-evictable OS/driver memory (excluding clean file pagecache from RPC weight cache files,
  # which Android MemAvailable under-counts due to watermarks even though it is immediately reclaimable).
  stats=$(adb -s "$dev" shell '
    awk "
      /^MemTotal:/     {t=\$2}
      /^MemFree:/      {f=\$2}
      /^Buffers:/      {b=\$2}
      /^Cached:/       {c=\$2}
      /^SReclaimable:/ {sr=\$2}
      /^Shmem:/        {sh=\$2}
      END {
        evictable = f + b + c + sr - sh
        if (evictable < 0) evictable = 0
        used = int((t - evictable) / 1024)
        printf \"%d %d\n\", int(t/1024), used
      }
    " /proc/meminfo 2>/dev/null
  ' </dev/null 2>/dev/null | tr -d '\r' || true)
  local total_mib used_mib
  total_mib=$(echo "$stats" | awk '{print $1}')
  used_mib=$(echo "$stats" | awk '{print $2}')
  if [ -z "$total_mib" ] || [ "$total_mib" -le 0 ] || [ -z "$used_mib" ] || [ "$used_mib" -lt 0 ]; then
    echo "$FIT_TARGET"
    return
  fi
  local safety_mib=$(( MIN_FREE_AVAIL_MIB > 1100 ? 1100 : MIN_FREE_AVAIL_MIB ))
  local needed=$(( used_mib + safety_mib ))
  if [ "$needed" -gt "$FIT_TARGET" ]; then
    echo "$needed"
  else
    echo "$FIT_TARGET"
  fi
}

generate_presets() {
  local rpc_csv="$1"
  local fit_csv="$2"
  local mem_csv="${3:-}"
  local -a rpcs=() fits=() mems=()
  IFS=',' read -r -a rpcs <<< "$rpc_csv"
  IFS=',' read -r -a fits <<< "$fit_csv"
  IFS=',' read -r -a mems <<< "$mem_csv"
  local n_devs="${#rpcs[@]}"

  # Pool 1: top 3 flagship devices (or all devices if <3) for 35B models
  local pool1_rpc="$rpc_csv"
  local pool1_fit="$fit_csv"
  local pool1_use_custom_split=0
  if [ "$n_devs" -ge 3 ]; then
    pool1_rpc="${rpcs[0]},${rpcs[1]},${rpcs[2]}"
    if [ "$RPC_DEVICE" = "Vulkan0" ]; then
      pool1_fit="8200,8200,8200"
    else
      pool1_fit="${fits[0]},${fits[1]},${fits[2]}"
      if [ "${mems[0]:-0}" -ge 14000 ] && [ "${mems[1]:-0}" -ge 14000 ] && [ "${mems[2]:-0}" -ge 14000 ]; then
        pool1_use_custom_split=1
      fi
    fi
  fi

  # Global [*] spans ALL connected devices (automatic full-cluster pool for >36 GB 50B-80B models)
  cat << PRE > "$PRESET_FILE"
[*]
rpc = $rpc_csv
fit = on
fit-target = $fit_csv
ctx-size = $CTX_SIZE
cache-type-k = $KV_CACHE_TYPE
cache-type-v = $KV_CACHE_TYPE
ctx-checkpoints = $CTX_CHECKPOINTS
checkpoint-min-step = $CHECKPOINT_MIN_STEP
cache-ram = $CACHE_RAM_FAST_MIB
cache-disk = $PROMPT_CACHE_DIR
cache-disk-max-size = $CACHE_DISK_MAX_MIB
cache-disk-min-tokens = $CACHE_DISK_MIN_TOKENS
timeout = $LLAMA_TIMEOUT
parallel = 1
flash-attn = on
jinja = true
reasoning = $REASONING
reasoning-preserve = $REASONING_PRESERVE
reasoning-budget = $REASONING_BUDGET
PRE

  PRELOAD_TARGETS=()
  if [ -f "$MODELS_DIR/qwen4b-tw-dpo-v2-q4_k_m.gguf" ] && [ "$n_devs" -ge 4 ]; then
    PRELOAD_TARGETS+=("qwen4b-tw-dpo-v2-q4_k_m")
  fi
  if [ -f "$MODELS_DIR/qwen4b-tw-dpo-v2-q8_0.gguf" ] && [ "$n_devs" -ge 5 ]; then
    PRELOAD_TARGETS+=("qwen4b-tw-dpo-v2-q8_0")
  fi
  if [ -f "$MODELS_DIR/gemma-4-e2b-it/gemma-4-E2B-it-Q4_0.gguf" ] && [ "$n_devs" -ge 6 ]; then
    PRELOAD_TARGETS+=("gemma-4-e2b-it")
  fi
  local pool1_mtp_cfg=""
  local transformer_lookup_cfg=""
  if [ "${ENABLE_AGENTIC_LOOKUP:-1}" = "1" ]; then
    transformer_lookup_cfg=$'\nspec-type = ngram-mod\nspec-ngram-mod-n-match = '"$LOOKUP_N_MATCH"$'\nspec-ngram-mod-n-min = '"$LOOKUP_N_MIN"$'\nspec-ngram-mod-n-max = '"$LOOKUP_N_MAX"
  fi
  local default_pool1_split="15,15,10"
  if [ "${ENABLE_MTP:-0}" = "1" ]; then
    pool1_mtp_cfg=$'\nspec-type = draft-mtp\nspec-draft-n-max = 1'
    default_pool1_split="15,15,11"
  elif [ "${ENABLE_RECURRENT_LOOKUP:-0}" = "1" ]; then
    pool1_mtp_cfg="$transformer_lookup_cfg"
  fi
  local pool1_cache_cfg=$'\ncache-ram = '"$CACHE_RAM_35B_MIB"
  local pool1_placement_cfg="fit-target = $pool1_fit"
  if [ "$pool1_use_custom_split" = "1" ]; then
    # Stage 3 optimal topology-aware 3x SM8750 placement: 15 layers each on RPC0/RPC1 (Native 20G USB 3.2)
    # and 10 layers (+ blk.40 if ENABLE_MTP=1) + 248K-vocab output.weight head on RPC2 (PCIe-switch USB), 0 host CPU layers.
    pool1_placement_cfg=$'fit = off\nn-gpu-layers = 99\ntensor-split = '"${POOL1_TENSOR_SPLIT:-$default_pool1_split}"
  fi

  if [ "${PREFER_35B_Q4_0}" = "1" ] && [ -f "$MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-Q4_0.gguf" ]; then
    cat << PRE >> "$PRESET_FILE"

[qwen4-35b-tw-ud35-vl-64k]
model = $MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-Q4_0.gguf
mmproj = $MODELS_DIR/qwen4-35b-tw-ud35-vl/mmproj-F16.gguf
rpc = $pool1_rpc
${pool1_placement_cfg}${pool1_cache_cfg}${pool1_mtp_cfg}
PRE
    PRELOAD_TARGETS+=("qwen4-35b-tw-ud35-vl-64k")
    if [ -f "$MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf" ]; then
      cat << PRE >> "$PRESET_FILE"

[qwen4-35b-tw-ud35-vl-ud-q4_k_xl]
model = $MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf
mmproj = $MODELS_DIR/qwen4-35b-tw-ud35-vl/mmproj-F16.gguf
rpc = $pool1_rpc
${pool1_placement_cfg}${pool1_cache_cfg}${pool1_mtp_cfg}
PRE
    fi
  else
    if [ -f "$MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf" ]; then
      cat << PRE >> "$PRESET_FILE"

[qwen4-35b-tw-ud35-vl-64k]
model = $MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf
mmproj = $MODELS_DIR/qwen4-35b-tw-ud35-vl/mmproj-F16.gguf
rpc = $pool1_rpc
${pool1_placement_cfg}${pool1_cache_cfg}${pool1_mtp_cfg}
PRE
      PRELOAD_TARGETS+=("qwen4-35b-tw-ud35-vl-64k")
    fi
    if [ -f "$MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-Q4_0.gguf" ]; then
      cat << PRE >> "$PRESET_FILE"

[qwen4-35b-tw-ud35-vl-q4_0]
model = $MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-Q4_0.gguf
mmproj = $MODELS_DIR/qwen4-35b-tw-ud35-vl/mmproj-F16.gguf
rpc = $pool1_rpc
${pool1_placement_cfg}${pool1_cache_cfg}${pool1_mtp_cfg}
PRE
    fi
  fi

  if [ -f "$MODELS_DIR/qwen4-35b-tw-dpo-v2.gguf" ]; then
    cat << PRE >> "$PRESET_FILE"

[qwen4-35b-tw-dpo-v2]
model = $MODELS_DIR/qwen4-35b-tw-dpo-v2.gguf
rpc = $pool1_rpc
${pool1_placement_cfg}${pool1_cache_cfg}${pool1_mtp_cfg}
PRE
    if [ ! -f "$MODELS_DIR/qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf" ]; then
      PRELOAD_TARGETS+=("qwen4-35b-tw-dpo-v2")
    fi
  fi

  # Pool 2: RPC3 dedicated fast 4B model when >=4 devices (e.g. 16 GB SM8650 @ 64K ctx); otherwise shares RPC0 on demand
  if [ -f "$MODELS_DIR/qwen4b-tw-dpo-v2-q4_k_m.gguf" ]; then
    if [ "$n_devs" -ge 4 ]; then
      local pool2_ctx=32768
      if [ "${mems[3]:-0}" -ge 14000 ]; then
        pool2_ctx=65536
      fi
      cat << PRE >> "$PRESET_FILE"

[qwen4b-tw-dpo-v2-q4_k_m]
model = $MODELS_DIR/qwen4b-tw-dpo-v2-q4_k_m.gguf
rpc = ${rpcs[3]}
fit-target = ${fits[3]}
ctx-size = $pool2_ctx
PRE
    else
      cat << PRE >> "$PRESET_FILE"

[qwen4b-tw-dpo-v2-q4_k_m]
model = $MODELS_DIR/qwen4b-tw-dpo-v2-q4_k_m.gguf
rpc = ${rpcs[0]}
fit-target = ${fits[0]}
PRE
    fi
  fi

  # Pool 3: RPC4 dedicated Q8_0 / utility model when >=5 devices (e.g. 12 GB MT6991Z @ 32K ctx); otherwise RPC3/RPC0 on demand
  if [ -f "$MODELS_DIR/qwen4b-tw-dpo-v2-q8_0.gguf" ]; then
    if [ "$n_devs" -ge 5 ]; then
      local pool3_ctx=16384
      if [ "${mems[4]:-0}" -ge 10500 ]; then
        pool3_ctx=32768
      fi
      cat << PRE >> "$PRESET_FILE"

[qwen4b-tw-dpo-v2-q8_0]
model = $MODELS_DIR/qwen4b-tw-dpo-v2-q8_0.gguf
rpc = ${rpcs[4]}
fit-target = ${fits[4]}
ctx-size = $pool3_ctx
PRE
    elif [ "$n_devs" -eq 4 ]; then
      cat << PRE >> "$PRESET_FILE"

[qwen4b-tw-dpo-v2-q8_0]
model = $MODELS_DIR/qwen4b-tw-dpo-v2-q8_0.gguf
rpc = ${rpcs[3]}
fit-target = ${fits[3]}
ctx-size = 16384
PRE
    else
      cat << PRE >> "$PRESET_FILE"

[qwen4b-tw-dpo-v2-q8_0]
model = $MODELS_DIR/qwen4b-tw-dpo-v2-q8_0.gguf
rpc = ${rpcs[0]}
fit-target = ${fits[0]}
PRE
    fi
  fi

  if [ -f "$MODELS_DIR/gemma-4-26b-a4b-it/gemma-4-26B-A4B-it-Q4_0.gguf" ]; then
    local gemma26_rpc="$pool1_rpc"
    local gemma26_fit="$pool1_fit"
    if [ "$n_devs" -ge 2 ] && [ "$RPC_DEVICE" != "Vulkan0" ]; then
      gemma26_rpc="${rpcs[0]},${rpcs[1]}"
      gemma26_fit="${fits[0]},${fits[1]}"
    fi
    cat << PRE >> "$PRESET_FILE"

[gemma-4-26b-a4b-it]
model = $MODELS_DIR/gemma-4-26b-a4b-it/gemma-4-26B-A4B-it-Q4_0.gguf
mmproj = $MODELS_DIR/gemma-4-26b-a4b-it/mmproj-gemma-4-26B-A4B-it-Q8_0.gguf
rpc = $gemma26_rpc
fit-target = $gemma26_fit
ubatch-size = 128${transformer_lookup_cfg}
PRE
  fi

  if [ -f "$MODELS_DIR/gemma-4-e2b-it/gemma-4-E2B-it-Q4_0.gguf" ]; then
    local gemma_e2b_rpc="${rpcs[0]}"
    local gemma_e2b_fit="${fits[0]}"
    local gemma_e2b_ctx=16384
    if [ "$n_devs" -ge 6 ]; then
      gemma_e2b_rpc="${rpcs[5]}"
      if [ "${mems[5]:-0}" -ge 10500 ]; then
        gemma_e2b_fit="${fits[5]}"
        gemma_e2b_ctx=32768
      else
        gemma_e2b_fit="2800"
      fi
    elif [ "$n_devs" -ge 4 ]; then
      gemma_e2b_rpc="${rpcs[3]}"
      gemma_e2b_fit="${fits[3]}"
    fi
    cat << PRE >> "$PRESET_FILE"

[gemma-4-e2b-it]
model = $MODELS_DIR/gemma-4-e2b-it/gemma-4-E2B-it-Q4_0.gguf
mmproj = $MODELS_DIR/gemma-4-e2b-it/mmproj-gemma-4-E2B-it-Q8_0.gguf
rpc = $gemma_e2b_rpc
fit-target = $gemma_e2b_fit
ctx-size = ${gemma_e2b_ctx}${transformer_lookup_cfg}
PRE
  fi

  if [ -f "$MODELS_DIR/neutrino-2/Neutrino-2-Q5_0.gguf" ]; then
    cat << PRE >> "$PRESET_FILE"

[neutrino-2-q5_0]
model = $MODELS_DIR/neutrino-2/Neutrino-2-Q5_0.gguf
rpc = $pool1_rpc
fit-target = $pool1_fit
PRE
  fi

  local glimmer_placement_cfg="fit-target = $pool1_fit"
  if [ "$pool1_use_custom_split" = "1" ]; then
    # 52 dense layers across 3x SM8750: 19 layers each on Native-USB3.2 RPC0/RPC1, 14 layers + output head on PCIe-switch RPC2.
    glimmer_placement_cfg=$'fit = off\nn-gpu-layers = 99\ntensor-split = '"${GLIMMER_TENSOR_SPLIT:-19,19,14}"
  fi
  if [ -f "$MODELS_DIR/muse-glimmer-1.5-chips-tw-dpo/muse-glimmer-1.5-chips-tw-dpo-UD-Q4_K_XL.gguf" ]; then
    cat << PRE >> "$PRESET_FILE"

[muse-glimmer-1.5-chips-tw-dpo]
model = $MODELS_DIR/muse-glimmer-1.5-chips-tw-dpo/muse-glimmer-1.5-chips-tw-dpo-UD-Q4_K_XL.gguf
rpc = $pool1_rpc
${glimmer_placement_cfg}${pool1_cache_cfg}
reasoning-effort = low
reasoning-budget = 64${transformer_lookup_cfg}
PRE
  fi
  if [ -f "$MODELS_DIR/muse-glimmer-1.5-chips-tw-dpo/muse-glimmer-1.5-chips-tw-dpo-Q4_0.gguf" ]; then
    cat << PRE >> "$PRESET_FILE"

[muse-glimmer-1.5-chips-tw-dpo-q4_0]
model = $MODELS_DIR/muse-glimmer-1.5-chips-tw-dpo/muse-glimmer-1.5-chips-tw-dpo-Q4_0.gguf
rpc = $pool1_rpc
${glimmer_placement_cfg}${pool1_cache_cfg}
reasoning-effort = low
reasoning-budget = 64${transformer_lookup_cfg}
PRE
  fi
  if [ -f "$MODELS_DIR/muse-glimmer-1.5-chips-tw-dpo/muse-glimmer-1.5-chips-tw-dpo-UD-Q5_K_XL.gguf" ]; then
    cat << PRE >> "$PRESET_FILE"

[muse-glimmer-1.5-chips-tw-dpo-q5_k_xl]
model = $MODELS_DIR/muse-glimmer-1.5-chips-tw-dpo/muse-glimmer-1.5-chips-tw-dpo-UD-Q5_K_XL.gguf
rpc = $pool1_rpc
${glimmer_placement_cfg}${pool1_cache_cfg}
reasoning-effort = low
reasoning-budget = 64${transformer_lookup_cfg}
PRE
  fi
  # Any extra .gguf files (>36 GB 50B-80B models, etc.) inherit [*] (all 5 devices!)
  for f in "$MODELS_DIR"/*.gguf; do
    [ -e "$f" ] || continue
    local name
    name=$(basename "$f" .gguf)
    if ! grep -qx "\[$name\]" "$PRESET_FILE"; then
      printf "\n[%s]\nmodel = %s\n" "$name" "$f" >> "$PRESET_FILE"
    fi
  done
}

start_all() {
  adb start-server </dev/null >/dev/null 2>&1 || true
  if systemctl --user is-active --quiet ollama.service 2>/dev/null; then
    echo "[cluster] Stopping ollama.service to free port $PORT..."
    systemctl --user stop ollama.service
  fi
  pkill -f "^python3 .*ollama-proxy\.py" 2>/dev/null || true
  pkill -x llama-server 2>/dev/null || true
  adb forward --remove-all 2>/dev/null || true

  local rpc_list=()
  local fit_list=()
  local mem_list=()
  local idx=0
  local raw_devs all_devs
  raw_devs=$(adb devices | awk 'NR>1 && $2=="device" {print $1}')

  if [ -z "$raw_devs" ]; then
    echo "[cluster] ERROR: No ADB devices detected." >&2
    exit 1
  fi
  all_devs=$(rank_heterogeneous_devices $raw_devs)

  for dev in $all_devs; do
    if ! timeout 4 adb -s "$dev" shell "echo ok" >/dev/null 2>&1; then
      echo "[cluster] WARN: Skipping $dev (adb shell failed/closed)" >&2
      continue
    fi

    local model brand
    model=$(adb -s "$dev" shell "getprop ro.product.model" 2>/dev/null | tr -d '\r')
    brand=$(adb -s "$dev" shell "getprop ro.product.brand" 2>/dev/null | tr -d '\r')

    local dev_bundle="$BUNDLE_DIR"
    local dev_rpc_device="$RPC_DEVICE"
    local dev_remote_dir="$REMOTE_DIR"
    if [[ "$RPC_DEVICE" == *HTP* || "$RPC_DEVICE" == *OpenCL* ]]; then
      if [ -d "$SNAPDRAGON_BUNDLE_DIR" ] && adb -s "$dev" shell "test -r /vendor/lib64/libcdsprpc.so" </dev/null >/dev/null 2>&1; then
        dev_bundle="$SNAPDRAGON_BUNDLE_DIR"
        dev_remote_dir="/data/local/tmp/llama-rpc-qcom"
      else
        echo "[cluster] INFO: $dev ($model) lacks Snapdragon HTP/OpenCL bundle or driver; falling back to CPU."
        dev_rpc_device="CPU"
      fi
    fi
    if [ "$dev_bundle" = "$BUNDLE_DIR" ] && [ -d "${BUNDLE_DIR}-v82" ] && ! adb -s "$dev" shell "grep -qw i8mm /proc/cpuinfo" </dev/null >/dev/null 2>&1; then
      dev_bundle="${BUNDLE_DIR}-v82"
    fi
    local local_cpu_size local_rpc_size local_bin_size
    local_cpu_size=$(stat -c%s "$dev_bundle/libggml-cpu.so")
    local_rpc_size=$(stat -c%s "$dev_bundle/libggml-rpc.so")
    local_bin_size=$(stat -c%s "$dev_bundle/ggml-rpc-server")

    local r_cpu_size r_rpc_size r_bin_size
    r_cpu_size=$(adb -s "$dev" shell "stat -c%s $dev_remote_dir/libggml-cpu.so 2>/dev/null || echo 0" </dev/null | tr -d '\r')
    r_rpc_size=$(adb -s "$dev" shell "stat -c%s $dev_remote_dir/libggml-rpc.so 2>/dev/null || echo 0" </dev/null | tr -d '\r')
    r_bin_size=$(adb -s "$dev" shell "stat -c%s $dev_remote_dir/ggml-rpc-server 2>/dev/null || echo 0" </dev/null | tr -d '\r')
    if [ "$r_cpu_size" != "$local_cpu_size" ] || [ "$r_rpc_size" != "$local_rpc_size" ] || [ "$r_bin_size" != "$local_bin_size" ]; then
      echo "[cluster] Pushing updated RPC bundle ($(basename "$dev_bundle")) to $dev ($model)..."
      adb -s "$dev" shell "mkdir -p $dev_remote_dir/cache" </dev/null
      adb -s "$dev" push "$dev_bundle/." "$dev_remote_dir/" </dev/null >/dev/null
      adb -s "$dev" shell "chmod +x $dev_remote_dir/ggml-rpc-server" </dev/null
    else
      adb -s "$dev" shell "mkdir -p $dev_remote_dir/cache" </dev/null
    fi

    local rndis_ip=""
    if [ "$USE_RNDIS" = "1" ]; then
      rndis_ip=$(ensure_rndis_ip "$dev")
    fi

    local dev_big_cores dev_threads dev_total_mib
    dev_big_cores=$(count_big_cores "$dev")
    dev_threads=$(detect_threads "$dev")
    dev_total_mib=$(adb -s "$dev" shell "awk '/^MemTotal:/ {printf \"%d\", \$2/1024}' /proc/meminfo 2>/dev/null" </dev/null | tr -d '\r' || echo 0)

    # Vivo OriginOS/FuntouchOS vivo-vperf-hal caps X4 Prime to 480 MHz and A720 to 1.28 GHz when screen sleeps;
    # keeping USB stay-on awake at minimum brightness=1 (<0.1 W OLED lockscreen) unlocks full 3.30 GHz clocks.
    local vivo_stayon_cmd=""
    if [ "${brand,,}" = "vivo" ]; then
      vivo_stayon_cmd="svc power stayon usb 2>/dev/null || true; settings put system screen_brightness_mode 0 2>/dev/null || true; settings put system screen_brightness 1 2>/dev/null || true; input keyevent 224 2>/dev/null || true;"
    fi
    adb -s "$dev" shell "${vivo_stayon_cmd} device_config put activity_manager max_phantom_processes 2147483647 2>/dev/null || true; settings put global settings_enable_monitor_phantom_procs false 2>/dev/null || true; settings put global sem_enhanced_cpu_responsiveness 1 2>/dev/null || true; settings put global restricted_device_performance '0, 0' 2>/dev/null || true; pkill -f '[g]gml-rpc-server' 2>/dev/null || true; am kill-all 2>/dev/null || true" >/dev/null 2>&1 || true
    for _ in $(seq 1 10); do
      adb -s "$dev" shell "pgrep -f '[g]gml-rpc-server'" >/dev/null 2>&1 || break
      sleep 0.5
    done

    local dev_fit
    dev_fit=$(calc_device_fit_target "$dev")

    # Stage 4 optimal threadpool defaults: on 5..8-big-core ARMv9 SoCs (SM8750 / MT6991Z / SM8650 / SM8550),
    # cpumask=auto pins worker threads to the top-frequency big/Prime cores and leaves cpu0..1 (or little cores)
    # dedicated to USB RNDIS softirqs; 110 ms active-window spin runs on the 3-node multi-phone pipeline.
    local dev_cpumask="${RPC_CPUMASK:-}"
    local dev_spin_ms="${RPC_SPIN_MS:-}"
    if [ -z "$dev_cpumask" ]; then
      if [ "${dev_big_cores:-0}" -ge 5 ]; then
        dev_cpumask="auto"
      else
        dev_cpumask="off"
      fi
    fi
    if [ -z "$dev_spin_ms" ]; then
      if [ "${dev_big_cores:-0}" -ge 8 ] && [ "${#rpc_list[@]}" -lt 3 ]; then
        dev_spin_ms=110
      else
        dev_spin_ms=0
      fi
    fi

    local rpc_env="ADSP_LIBRARY_PATH=$dev_remote_dir LD_LIBRARY_PATH=$dev_remote_dir HOME=$dev_remote_dir XDG_CACHE_HOME=$dev_remote_dir/cache GGML_HEXAGON_MBUF=${HEXAGON_MBUF:-1024M:1024M:2400M} GGML_RPC_POLL=${RPC_POLL:-50} GGML_RPC_SPIN_MS=$dev_spin_ms GGML_RPC_SPIN_ADAPTIVE=${RPC_SPIN_ADAPTIVE:-1} GGML_RPC_CPUMASK=$dev_cpumask GGML_RPC_STRICT_CPU=${RPC_STRICT_CPU:-0} GGML_RPC_PRIO=${RPC_PRIO:-0} GGML_RPC_UFS_KEEPWARM_MS=$UFS_KEEPWARM_MS GGML_RPC_PROFILE=${RPC_PROFILE:-0} GGML_RPC_PROFILE_EVERY=${RPC_PROFILE_EVERY:-40} GGML_MOE_PROFILE=${MOE_PROFILE:-0} GGML_MOE_PROFILE_EVERY=${MOE_PROFILE_EVERY:-40}"
    if [ -n "$rndis_ip" ]; then
      echo "[cluster] Starting RPC ($dev_rpc_device -t $dev_threads, spin=${dev_spin_ms}ms, mask=$dev_cpumask, fit-target=${dev_fit}MiB) on $dev ($model) -> direct USB RNDIS ${rndis_ip}:${BASE_RPC_PORT}..."
      adb -s "$dev" shell "nohup sh -c 'cd $dev_remote_dir && $rpc_env exec ./ggml-rpc-server -H 0.0.0.0 -p $BASE_RPC_PORT -d $dev_rpc_device -t $dev_threads -c' </dev/null >$dev_remote_dir/rpc.log 2>&1 &" </dev/null >/dev/null 2>&1
      rpc_list+=("${rndis_ip}:${BASE_RPC_PORT}")
      fit_list+=("$dev_fit")
      mem_list+=("${dev_total_mib:-0}")
    else
      local port=$((BASE_RPC_PORT + idx))
      idx=$((idx + 1))
      echo "[cluster] Starting RPC ($dev_rpc_device -t $dev_threads, spin=${dev_spin_ms}ms, mask=$dev_cpumask, fit-target=${dev_fit}MiB) on $dev ($model) -> adb forward 127.0.0.1:$port..."
      adb -s "$dev" shell "nohup sh -c 'cd $dev_remote_dir && $rpc_env exec ./ggml-rpc-server -H 127.0.0.1 -p $BASE_RPC_PORT -d $dev_rpc_device -t $dev_threads -c' </dev/null >$dev_remote_dir/rpc.log 2>&1 &" </dev/null >/dev/null 2>&1
      adb -s "$dev" forward "tcp:$port" "tcp:$BASE_RPC_PORT" >/dev/null
      rpc_list+=("127.0.0.1:$port")
      fit_list+=("$dev_fit")
      mem_list+=("${dev_total_mib:-0}")
    fi
  done

  if [ "${#rpc_list[@]}" -eq 0 ]; then
    echo "[cluster] ERROR: No reachable ADB phones available." >&2
    exit 1
  fi

  sleep 2
  local rpc_csv fit_csv mem_csv
  rpc_csv=$(IFS=,; echo "${rpc_list[*]}")
  fit_csv=$(IFS=,; echo "${fit_list[*]}")
  mem_csv=$(IFS=,; echo "${mem_list[*]}")
  generate_presets "$rpc_csv" "$fit_csv" "$mem_csv"

  echo "[cluster] Verifying RPC devices ($rpc_csv):"
  LD_LIBRARY_PATH="$HOST_DIR" "$HOST_DIR/llama-server" --rpc "$rpc_csv" --list-devices

  local eff_models_max="$MODELS_MAX"
  if [ "$eff_models_max" = "auto" ]; then
    if [ "${#rpc_list[@]}" -ge 6 ]; then
      eff_models_max=4
    elif [ "${#rpc_list[@]}" -eq 5 ]; then
      eff_models_max=3
    elif [ "${#rpc_list[@]}" -eq 4 ]; then
      eff_models_max=2
    else
      eff_models_max=1
    fi
  fi

  mkdir -p "$PROMPT_CACHE_DIR"
  echo "[cluster] Starting llama-server backend on 127.0.0.1:$BACKEND_PORT (preset: $PRESET_FILE, models-max: $eff_models_max, cache-ram: ${CACHE_RAM_35B_MIB}MiB, cache-disk: $PROMPT_CACHE_DIR)..."
  setsid env LD_LIBRARY_PATH="$HOST_DIR" \
    GGML_RPC_LOGITS_TOPK="${RPC_LOGITS_TOPK:-1024}" \
    GGML_RPC_GRAPH_HASH_CACHE="${RPC_GRAPH_HASH_CACHE:-1}" \
    GGML_RPC_BATCH_COALESCE="$RPC_BATCH_COALESCE" \
    GGML_RPC_PROFILE="${RPC_PROFILE:-0}" \
    GGML_RPC_PROFILE_EVERY="${RPC_PROFILE_EVERY:-40}" \
    "$HOST_DIR/llama-server" \
      --host 127.0.0.1 \
      --port "$BACKEND_PORT" \
      --timeout "$LLAMA_TIMEOUT" \
      --models-preset "$PRESET_FILE" \
      --models-max "$eff_models_max" \
      </dev/null >"$SERVER_LOG" 2>&1 &

  sleep 2
  echo "[cluster] Starting Ollama+OpenAI proxy on http://$HOST:$PORT -> 127.0.0.1:$BACKEND_PORT..."
  setsid env PROXY_HOST="$HOST" PROXY_PORT="$PORT" LLAMA_BACKEND_PORT="$BACKEND_PORT" MODELS_DIR="$MODELS_DIR" PRESET_FILE="$PRESET_FILE" DASH_PORT="$DASH_PORT" \
    python3 "$BASE_DIR/ollama-proxy.py" \
    </dev/null >"$PROXY_LOG" 2>&1 &

  echo "[cluster] Starting dashboard on http://$HOST:$DASH_PORT ..."
  if systemctl --user cat allm-dashboard.service >/dev/null 2>&1; then
    systemctl --user restart allm-dashboard.service
  else
    pkill -f "[d]ashboard\.py" 2>/dev/null || true
    setsid env DASH_PORT="$DASH_PORT" PROXY_PORT="$PORT" LLAMA_BACKEND_PORT="$BACKEND_PORT" LLAMA_RPC_DIR="$BASE_DIR" \
      bash -c 'while true; do python3 "'"$BASE_DIR"'/dashboard.py"; sleep 2; done' \
      </dev/null >"$DASH_LOG" 2>&1 &
  fi

  if [ "$PRELOAD_MODELS" = "1" ] && [ "${#PRELOAD_TARGETS[@]}" -gt 0 ]; then
    echo "[cluster] Queuing sequential resident model preload: ${PRELOAD_TARGETS[*]}"
    setsid bash -c '
      sleep 2
      for m in "$@"; do
        curl -sf -X POST "http://127.0.0.1:'"$BACKEND_PORT"'/models/load" \
          -H "Content-Type: application/json" \
          -d "{\"model\":\"$m\"}" >/dev/null 2>&1 || true
        for _ in $(seq 1 120); do
          st=$(curl -sf "http://127.0.0.1:'"$BACKEND_PORT"'/v1/models" 2>/dev/null | python3 -c "
import sys, json
try:
    for x in json.load(sys.stdin).get(\"data\", []):
        if x.get(\"id\") == sys.argv[1]:
            print((x.get(\"status\") or {}).get(\"value\", \"\"))
            break
except Exception:
    pass
" "$m")
          if [ -z "$st" ] || [ "$st" = "loaded" ] || [ "$st" = "failed" ]; then
            break
          fi
          sleep 2
        done
      done
    ' _ "${PRELOAD_TARGETS[@]}" </dev/null >/dev/null 2>&1 &
  fi

  sleep 1
  if port_is_listening "$PORT"; then
    local lan_ip
    lan_ip=$(host_primary_ip)
    echo "[cluster] Ready! Ollama & OpenAI API + Web UI: http://${lan_ip}:${PORT} (backend=$RPC_DEVICE, threads=$RPC_THREADS, ctx=$CTX_SIZE, kv=$KV_CACHE_TYPE)"
    echo "[cluster] Dashboard: http://${lan_ip}:${DASH_PORT}/  (or http://${lan_ip}:${PORT}/dashboard/)"
  else
    echo "[cluster] ERROR: proxy failed to listen on port $PORT." >&2
    tail -n 20 "$PROXY_LOG" "$SERVER_LOG" >&2
    exit 1
  fi
}

status_all() {
  adb start-server </dev/null >/dev/null 2>&1 || true
  echo "=== ADB Devices ==="
  adb devices -l
  echo "=== USB RNDIS Interfaces ==="
  python3 -c '
out = []
try:
    with open("/proc/net/route") as f:
        next(f, None)
        for line in f:
            p = line.split()
            if len(p) >= 8 and (p[0].startswith("enx") or p[0].startswith("usb")) and p[2] == "00000000":
                d = int(p[1], 16)
                out.append(f"  {p[0]} ({d&255}.{(d>>8)&255}.{(d>>16)&255}.0/24)")
except Exception:
    pass
print("\n".join(out) if out else "  (none)")
'
  echo "=== Phone RPC Processes ==="
  for dev in $(adb devices | awk 'NR>1 && $2=="device" {print $1}'); do
    if timeout 3 adb -s "$dev" shell "echo ok" >/dev/null 2>&1; then
      local ipaddr p
      ipaddr=$(adb -s "$dev" shell "ip -4 -o addr show 2>/dev/null | awk '\$2 ~ /^(rndis|usb|ncm)[0-9]*\$/ {split(\$4,a,\"/\"); print a[1]; exit}'" 2>/dev/null | tr -d '\r' || true)
      p=$(adb -s "$dev" shell "pgrep -af ggml-rpc-server | grep -v pgrep || echo STOPPED" | tr -d '\r')
      echo "  $dev (rndis0=${ipaddr:-none}): $p"
    else
      echo "  $dev: UNREACHABLE"
    fi
  done
  echo "=== Host Processes ==="
  pgrep -af "ollama-proxy.py|llama-server|dashboard.py" || echo "  STOPPED"
  for p in "$PORT" "$BACKEND_PORT" "$DASH_PORT"; do
    if port_is_listening "$p"; then
      echo "  tcp :$p LISTENING"
    fi
  done
  echo "=== Available Models ==="
  curl -s "http://127.0.0.1:$BACKEND_PORT/v1/models" 2>/dev/null | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    for m in d.get(\"data\", []):
        print(\" \", m[\"id\"], \"->\", m.get(\"status\", {}).get(\"value\", \"unknown\"))
except Exception:
    print(\"  (backend not reachable)\")
"
}

case "${1:-status}" in
  start)   start_all ;;
  stop)    stop_all ;;
  restart) stop_all; start_all ;;
  status)  status_all ;;
  logs)    tail -n 40 "$PROXY_LOG" "$SERVER_LOG" ;;
  *) echo "Usage: $0 {start|stop|restart|status|logs}"; exit 1 ;;
esac
