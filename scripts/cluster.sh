#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$HOME/llama-rpc"
HOST_DIR="$BASE_DIR/host"
BUNDLE_DIR="$BASE_DIR/phone-bundle-vk"
MODELS_DIR="${MODELS_DIR:-$BASE_DIR/models}"
PRESET_FILE="$BASE_DIR/models-preset.ini"
SERVER_LOG="$BASE_DIR/server.log"
PROXY_LOG="$BASE_DIR/proxy.log"
DASH_LOG="$BASE_DIR/dashboard.log"
DASH_PORT="${DASH_PORT:-11500}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-11434}"
BACKEND_PORT="${BACKEND_PORT:-11435}"
CTX_SIZE="${CTX_SIZE:-32768}"
RPC_DEVICE="${RPC_DEVICE:-CPU}"
RPC_THREADS="${RPC_THREADS:-6}"
REASONING="${REASONING:-off}"
# CPU reports real physical RAM (~15.1 GiB); Vulkan reports RAM+swap (~19.2 GiB)
if [ "$RPC_DEVICE" = "Vulkan0" ]; then
  FIT_TARGET="${FIT_TARGET:-8200}"
else
  FIT_TARGET="${FIT_TARGET:-3200}"
fi
BASE_RPC_PORT="${BASE_RPC_PORT:-50052}"
USE_RNDIS="${USE_RNDIS:-1}"
REMOTE_DIR="/data/local/tmp/llama-rpc-vk"

stop_all() {
  echo "[cluster] Stopping dashboard, ollama-proxy and llama-server..."
  pkill -f "^python3 .*dashboard\.py" 2>/dev/null || true
  pkill -f "^python3 .*ollama-proxy\.py" 2>/dev/null || true
  pkill -x llama-server 2>/dev/null || true
  sleep 1
  for dev in $(adb devices | awk 'NR>1 && $2=="device" {print $1}'); do
    if timeout 3 adb -s "$dev" shell "echo ok" >/dev/null 2>&1; then
      echo "[cluster] Stopping ggml-rpc-server on $dev..."
      adb -s "$dev" shell "pkill -f ggml-rpc-server 2>/dev/null || true" >/dev/null 2>&1 || true
    fi
  done
  adb forward --remove-all 2>/dev/null || true
}

ensure_rndis_ip() {
  local dev="$1"
  local ipaddr
  ipaddr=$(adb -s "$dev" shell "ip -4 -o addr show rndis0 2>/dev/null | awk '{print \$4}' | cut -d/ -f1" 2>/dev/null | tr -d '\r' || true)
  if [ -z "$ipaddr" ] && [ "$USE_RNDIS" = "1" ]; then
    echo "[cluster] Enabling USB RNDIS Ethernet on $dev..." >&2
    adb -s "$dev" shell "svc usb setFunctions rndis" >/dev/null 2>&1 || true
    for _ in 1 2 3 4 5 6; do
      sleep 1
      ipaddr=$(adb -s "$dev" shell "ip -4 -o addr show rndis0 2>/dev/null | awk '{print \$4}' | cut -d/ -f1" 2>/dev/null | tr -d '\r' || true)
      if [ -n "$ipaddr" ] && ping -c 1 -W 1 "$ipaddr" >/dev/null 2>&1; then
        break
      fi
    done
  fi
  if [ -n "$ipaddr" ] && ping -c 1 -W 1 "$ipaddr" >/dev/null 2>&1; then
    echo "$ipaddr"
  fi
}

generate_presets() {
  local rpc_csv="$1"
  cat << PRE > "$PRESET_FILE"
[*]
rpc = $rpc_csv
fit = on
fit-target = $FIT_TARGET
ctx-size = $CTX_SIZE
flash-attn = on
jinja = true
reasoning = $REASONING

[qwen4-35b-tw-dpo-v2]
model = $MODELS_DIR/qwen4-35b-tw-dpo-v2.gguf
# built-in MTP head, 1 draft token: +11% decode (n=2/3 were slower)
spec-type = draft-mtp
spec-draft-n-max = 1

[qwen4b-tw-dpo-v2-q4_k_m]
model = $MODELS_DIR/qwen4b-tw-dpo-v2-q4_k_m.gguf
device = RPC0

[qwen4b-tw-dpo-v2-q8_0]
model = $MODELS_DIR/qwen4b-tw-dpo-v2-q8_0.gguf
device = RPC0
PRE
  # Also auto-include any extra .gguf files user drops into MODELS_DIR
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
  if systemctl --user is-active --quiet ollama.service 2>/dev/null; then
    echo "[cluster] Stopping ollama.service to free port $PORT..."
    systemctl --user stop ollama.service
  fi
  pkill -f "^python3 .*ollama-proxy\.py" 2>/dev/null || true
  pkill -x llama-server 2>/dev/null || true
  adb forward --remove-all 2>/dev/null || true

  local rpc_list=()
  local idx=0
  local all_devs
  all_devs=$(adb devices | awk 'NR>1 && $2=="device" {print $1}')

  if [ -z "$all_devs" ]; then
    echo "[cluster] ERROR: No ADB devices detected." >&2
    exit 1
  fi

  local local_cpu_size local_vk_size
  local_cpu_size=$(stat -c%s "$BUNDLE_DIR/libggml-cpu.so")
  local_vk_size=$(stat -c%s "$BUNDLE_DIR/libggml-vulkan.so")

  for dev in $all_devs; do
    if ! timeout 4 adb -s "$dev" shell "echo ok" >/dev/null 2>&1; then
      echo "[cluster] WARN: Skipping $dev (adb shell failed/closed)" >&2
      continue
    fi

    local model
    model=$(adb -s "$dev" shell "getprop ro.product.model" 2>/dev/null | tr -d '\r')

    local r_cpu_size r_vk_size
    r_cpu_size=$(adb -s "$dev" shell "stat -c%s $REMOTE_DIR/libggml-cpu.so 2>/dev/null || echo 0" | tr -d '\r')
    r_vk_size=$(adb -s "$dev" shell "stat -c%s $REMOTE_DIR/libggml-vulkan.so 2>/dev/null || echo 0" | tr -d '\r')
    if [ "$r_cpu_size" != "$local_cpu_size" ] || [ "$r_vk_size" != "$local_vk_size" ]; then
      echo "[cluster] Pushing updated RPC bundle to $dev ($model)..."
      adb -s "$dev" shell "mkdir -p $REMOTE_DIR/cache"
      adb -s "$dev" push "$BUNDLE_DIR/." "$REMOTE_DIR/" >/dev/null
      adb -s "$dev" shell "chmod +x $REMOTE_DIR/ggml-rpc-server"
    else
      adb -s "$dev" shell "mkdir -p $REMOTE_DIR/cache"
    fi

    local rndis_ip=""
    if [ "$USE_RNDIS" = "1" ]; then
      rndis_ip=$(ensure_rndis_ip "$dev")
    fi

    adb -s "$dev" shell "pkill -f ggml-rpc-server 2>/dev/null || true" >/dev/null 2>&1 || true

    if [ -n "$rndis_ip" ]; then
      echo "[cluster] Starting RPC ($RPC_DEVICE -t $RPC_THREADS) on $dev ($model) -> direct USB RNDIS ${rndis_ip}:50052..."
      adb -s "$dev" shell "nohup sh -c 'cd $REMOTE_DIR && LD_LIBRARY_PATH=$REMOTE_DIR XDG_CACHE_HOME=$REMOTE_DIR/cache exec ./ggml-rpc-server -H 0.0.0.0 -p 50052 -d $RPC_DEVICE -t $RPC_THREADS -c' </dev/null >$REMOTE_DIR/rpc.log 2>&1 &" </dev/null >/dev/null 2>&1
      rpc_list+=("${rndis_ip}:50052")
    else
      local port=$((BASE_RPC_PORT + idx))
      idx=$((idx + 1))
      echo "[cluster] Starting RPC ($RPC_DEVICE -t $RPC_THREADS) on $dev ($model) -> adb forward 127.0.0.1:$port..."
      adb -s "$dev" shell "nohup sh -c 'cd $REMOTE_DIR && LD_LIBRARY_PATH=$REMOTE_DIR XDG_CACHE_HOME=$REMOTE_DIR/cache exec ./ggml-rpc-server -H 127.0.0.1 -p 50052 -d $RPC_DEVICE -t $RPC_THREADS -c' </dev/null >$REMOTE_DIR/rpc.log 2>&1 &" </dev/null >/dev/null 2>&1
      adb -s "$dev" forward "tcp:$port" tcp:50052 >/dev/null
      rpc_list+=("127.0.0.1:$port")
    fi
  done

  if [ "${#rpc_list[@]}" -eq 0 ]; then
    echo "[cluster] ERROR: No reachable ADB phones available." >&2
    exit 1
  fi

  sleep 2
  local rpc_csv
  rpc_csv=$(IFS=,; echo "${rpc_list[*]}")
  generate_presets "$rpc_csv"

  echo "[cluster] Verifying RPC devices ($rpc_csv):"
  LD_LIBRARY_PATH="$HOST_DIR" "$HOST_DIR/llama-server" --rpc "$rpc_csv" --list-devices

  echo "[cluster] Starting llama-server backend on 127.0.0.1:$BACKEND_PORT (preset: $PRESET_FILE)..."
  setsid env LD_LIBRARY_PATH="$HOST_DIR" \
    "$HOST_DIR/llama-server" \
      --host 127.0.0.1 \
      --port "$BACKEND_PORT" \
      --models-preset "$PRESET_FILE" \
      --models-max 1 \
      </dev/null >"$SERVER_LOG" 2>&1 &

  sleep 2
  echo "[cluster] Starting Ollama+OpenAI proxy on http://$HOST:$PORT -> 127.0.0.1:$BACKEND_PORT..."
  setsid env PROXY_HOST="$HOST" PROXY_PORT="$PORT" LLAMA_BACKEND_PORT="$BACKEND_PORT" MODELS_DIR="$MODELS_DIR" DASH_PORT="$DASH_PORT" \
    python3 "$BASE_DIR/ollama-proxy.py" \
    </dev/null >"$PROXY_LOG" 2>&1 &

  echo "[cluster] Starting dashboard on http://$HOST:$DASH_PORT ..."
  pkill -f "^python3 .*dashboard\.py" 2>/dev/null || true
  setsid env DASH_PORT="$DASH_PORT" PROXY_PORT="$PORT" LLAMA_BACKEND_PORT="$BACKEND_PORT" LLAMA_RPC_DIR="$BASE_DIR" \
    python3 "$BASE_DIR/dashboard.py" \
    </dev/null >"$DASH_LOG" 2>&1 &

  sleep 1
  if ss -tln | grep -q ":$PORT "; then
    local lan_ip
    lan_ip=$(hostname -I | awk '{print $1}')
    echo "[cluster] Ready! Ollama & OpenAI API + Web UI: http://${lan_ip}:${PORT} (backend=$RPC_DEVICE, threads=$RPC_THREADS)"
    echo "[cluster] Dashboard: http://${lan_ip}:${DASH_PORT}/  (or http://${lan_ip}:${PORT}/dashboard/)"
  else
    echo "[cluster] ERROR: proxy failed to listen on port $PORT." >&2
    tail -n 20 "$PROXY_LOG" "$SERVER_LOG" >&2
    exit 1
  fi
}

status_all() {
  echo "=== ADB Devices ==="
  adb devices -l
  echo "=== USB RNDIS Interfaces ==="
  ip -br addr | grep -E "enx|usb" || echo "  (none)"
  echo "=== Phone RPC Processes ==="
  for dev in $(adb devices | awk 'NR>1 && $2=="device" {print $1}'); do
    if timeout 3 adb -s "$dev" shell "echo ok" >/dev/null 2>&1; then
      local ipaddr p
      ipaddr=$(adb -s "$dev" shell "ip -4 -o addr show rndis0 2>/dev/null | awk '{print \$4}' | cut -d/ -f1" 2>/dev/null | tr -d '\r' || true)
      p=$(adb -s "$dev" shell "pgrep -af ggml-rpc-server | grep -v pgrep || echo STOPPED" | tr -d '\r')
      echo "  $dev (rndis0=${ipaddr:-none}): $p"
    else
      echo "  $dev: UNREACHABLE"
    fi
  done
  echo "=== Host Processes ==="
  pgrep -af "ollama-proxy.py|llama-server|dashboard.py" || echo "  STOPPED"
  ss -tlnp | grep -E ":$PORT |:$BACKEND_PORT |:$DASH_PORT " || true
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
