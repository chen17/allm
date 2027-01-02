#!/usr/bin/env python3
"""Android LLM cluster dashboard (stdlib only).

Polls every phone over adb, the llama-server backend, the Ollama/OpenAI proxy and
the llama-server log, and serves a live web page.

  http://<HOST_IP>:11500/            (direct)
  http://<HOST_IP>:11434/dashboard/  (through ollama-proxy.py)
"""
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE_DIR = os.path.expanduser(os.environ.get("LLAMA_RPC_DIR", "~/llama-rpc"))
LISTEN_HOST = os.environ.get("DASH_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("DASH_PORT", "11500"))
PROXY_PORT = int(os.environ.get("PROXY_PORT", "11434"))
BACKEND_PORT = int(os.environ.get("LLAMA_BACKEND_PORT", "11435"))
# Power saving: phones are only polled while someone is viewing the page.
POLL_ACTIVE_S = float(os.environ.get("DASH_POLL_ACTIVE_S", "2"))     # while generating
POLL_IDLE_S = float(os.environ.get("DASH_POLL_IDLE_S", "15"))        # viewer present, cluster idle
SLOW_S = float(os.environ.get("DASH_SLOW_S", "60"))                  # battery / temperature / IP refresh
VIEWER_TIMEOUT_S = float(os.environ.get("DASH_VIEWER_TIMEOUT_S", "30"))  # no page fetch -> stop polling phones
ACTIVE_HOLD_S = float(os.environ.get("DASH_ACTIVE_HOLD_S", "30"))    # stay in fast mode after a request
ALWAYS_ON = os.environ.get("DASH_ALWAYS_ON", "0") == "1"             # poll phones even with no viewer
SHOW_SERIAL = os.environ.get("DASH_SHOW_SERIAL", "0") == "1"
SERVER_LOG = os.path.join(BASE_DIR, "server.log")
PRESET_FILE = os.path.join(BASE_DIR, "models-preset.ini")
HISTORY = 150  # samples kept per series

# Fast tier: a handful of procfs/sysfs reads, no binder calls.
FAST_SCRIPT = r"""
echo "stat=$(head -n1 /proc/stat)"
grep -E '^(MemTotal|MemAvailable):' /proc/meminfo | sed 's/: */=/; s/ kB//'
p=$(pidof ggml-rpc-server)
if [ -n "$p" ]; then
  p=${p%% *}
  echo "rss=$(grep VmRSS /proc/$p/status | tr -dc 0-9)"
  echo "rpc_cmd=$(tr '\0' ' ' < /proc/$p/cmdline)"
fi
echo "gpu_busy=$(tr -dc 0-9 < /sys/class/kgsl/kgsl-3d0/gpu_busy_percentage 2>/dev/null)"
echo "gpu_hz=$(cat /sys/class/kgsl/kgsl-3d0/devfreq/cur_freq 2>/dev/null)"
echo "cpu_perf_khz=$(cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_cur_freq 2>/dev/null)"
echo "cpu_prime_khz=$(cat /sys/devices/system/cpu/cpu7/cpufreq/scaling_cur_freq 2>/dev/null)"
"""

# Slow tier (every SLOW_S): temperatures from pre-discovered zones, battery (binder call), RNDIS IP.
SLOW_SCRIPT = r"""
echo "tc=$(cat {cpu_zones} 2>/dev/null | tr '\n' ' ')"
echo "tg=$(cat {gpu_zones} 2>/dev/null | tr '\n' ' ')"
dumpsys battery 2>/dev/null | grep -E '^ *(level|temperature|status|AC powered|USB powered):' | sed 's/^ *//; s/: */=/'
echo "ip=$(ip -4 -o addr show 2>/dev/null | awk '$2 ~ /^(rndis|usb|ncm)[0-9]*$/ {print $4; exit}')"
"""

# Once per phone: identity + which thermal zones to read later.
STATIC_SCRIPT = r"""
echo "model=$(getprop ro.product.model)"
echo "android=$(getprop ro.build.version.release)"
echo "soc=$(getprop ro.soc.model)"
for z in /sys/class/thermal/thermal_zone*; do
  t=$(cat $z/type 2>/dev/null)
  case "$t" in cpu-*|cpuss-*) echo "zc=$z/temp";; gpuss-*) echo "zg=$z/temp";; esac
done
"""


def sh(cmd, timeout=8):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def parse_kv(text):
    out, multi = {}, {}
    for line in text.splitlines():
        line = line.strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k in ("zc", "zg"):
            multi.setdefault(k, []).append(v)
        else:
            out[k] = v
    return out, multi


def to_int(v, default=0):
    try:
        return int(float(v))
    except Exception:
        return default


def mask(serial):
    return serial if SHOW_SERIAL else ("•••" + serial[-3:])


def http_json(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


class Collector:
    def __init__(self):
        self.lock = threading.Lock()
        self.phone_lock = threading.Lock()
        self.static = {}          # serial -> {model, android, soc}
        self.prev_cpu = {}        # serial -> (total, idle)
        self.prev_net = {}        # iface -> (t, rx, tx)
        self.prev_host_cpu = None
        self.phone_hist = {}      # serial -> {"cpu": deque, "rss": deque}
        self.host_hist = deque(maxlen=HISTORY)
        self.log_offset = 0
        self.log_inode = None
        self.pending = {}
        self.port_models = {}
        self.live_gen = {}
        self.tg_hist = deque(maxlen=HISTORY)
        self.requests = deque(maxlen=60)
        self.totals = {"gen_tokens": 0, "prompt_tokens": 0, "requests": 0}
        self.snapshot = {
            "host": {"llama_server": False, "proxy": False, "mem_total_kb": 0, "mem_avail_kb": 0, "load": [], "hist_cpu": []},
            "phones": [],
            "models": [],
            "loaded_models": [],
            "proxy": {"inflight": 0, "total": 0, "errors": 0},
            "recent_http": [],
            "recent_gen": [],
            "live_gen": [],
            "tg_hist": [],
            "totals": dict(self.totals),
            "cluster": {"phones_online": 0, "rpc_running": 0, "mem_total_kb": 0, "mem_avail_kb": 0, "rss_kb": 0},
        }
        self.slow = {}            # serial -> (ts, dict) cached slow-tier metrics
        self.last_view = 0.0
        self.wake = threading.Event()
        self.mode = "paused"
        self.adb_calls = 0
        self.adb_calls_window = deque(maxlen=600)

    def viewed(self):
        idle = (time.time() - self.last_view) > VIEWER_TIMEOUT_S
        self.last_view = time.time()
        if idle:
            self.wake.set()

    def adb(self, serial, script):
        with self.phone_lock:
            self.adb_calls += 1
            self.adb_calls_window.append(time.time())
        return sh(["adb", "-s", serial, "shell", script])

    # ---------- phones ----------
    def poll_phone(self, serial, results):
        with self.phone_lock:
            has_static = serial in self.static
        if not has_static:
            kv, multi = parse_kv(self.adb(serial, STATIC_SCRIPT))
            if kv:
                kv["zc"], kv["zg"] = multi.get("zc", []), multi.get("zg", [])
                with self.phone_lock:
                    self.static[serial] = kv
        kv, _ = parse_kv(self.adb(serial, FAST_SCRIPT))
        if not kv:
            with self.phone_lock:
                results[serial] = {"serial": serial, "online": False}
            return
        now = time.time()
        with self.phone_lock:
            slow_ts, slow = self.slow.get(serial, (0, {}))
            st = dict(self.static.get(serial, {}))
        if now - slow_ts >= SLOW_S:
            script = SLOW_SCRIPT.replace("{cpu_zones}", " ".join(st.get("zc", [])) or "/dev/null") \
                                .replace("{gpu_zones}", " ".join(st.get("zg", [])) or "/dev/null")
            skv, _ = parse_kv(self.adb(serial, script))
            if skv:
                slow_ts, slow = now, skv
                with self.phone_lock:
                    self.slow[serial] = (slow_ts, slow)
        cpu_pct = None
        parts = kv.get("stat", "").split()
        if len(parts) >= 8:
            vals = [int(x) for x in parts[1:9]]
            total, idle = sum(vals), vals[3] + vals[4]
            with self.phone_lock:
                prev = self.prev_cpu.get(serial)
                if prev and total > prev[0]:
                    cpu_pct = round(100.0 * (1 - (idle - prev[1]) / (total - prev[0])), 1)
                self.prev_cpu[serial] = (total, idle)
        tc = [to_int(x) / 1000 for x in slow.get("tc", "").split() if to_int(x) > 0]
        tg = [to_int(x) / 1000 for x in slow.get("tg", "").split() if to_int(x) > 0]
        rpc_cmd = kv.get("rpc_cmd", "")
        dev = re.search(r"-d (\S+)", rpc_cmd)
        thr = re.search(r"-t (\d+)", rpc_cmd)
        ip = slow.get("ip", "")
        entry = {
            "serial": serial,
            "online": True,
            "cpu_pct": cpu_pct,
            "mem_total_kb": to_int(kv.get("MemTotal")),
            "mem_avail_kb": to_int(kv.get("MemAvailable")),
            "rss_kb": to_int(kv.get("rss")),
            "rpc_running": bool(rpc_cmd),
            "rpc_device": dev.group(1) if dev else None,
            "rpc_threads": int(thr.group(1)) if thr else None,
            "gpu_busy": to_int(kv.get("gpu_busy"), None) if kv.get("gpu_busy") else None,
            "gpu_mhz": to_int(kv.get("gpu_hz")) // 1_000_000,
            "f_perf_mhz": to_int(kv.get("cpu_perf_khz")) // 1000,
            "f_prime_mhz": to_int(kv.get("cpu_prime_khz")) // 1000,
            "cpu_temp": round(max(tc), 1) if tc else None,
            "gpu_temp": round(max(tg), 1) if tg else None,
            "battery": to_int(slow.get("level"), None),
            "batt_temp": to_int(slow.get("temperature")) / 10 if slow.get("temperature") else None,
            "charging": slow.get("status") in ("2", "5") or slow.get("USB powered") == "true" or slow.get("AC powered") == "true",
            "ip": ip.split("/")[0],
            "slow_age_s": round(now - slow_ts) if slow_ts else None,
        }
        with self.phone_lock:
            results[serial] = entry

    def host_ifaces(self):
        """Map /24 subnet prefix (e.g. '10.x.y') -> host interface via /proc/net/route.
        Avoids spawning `ip addr` which acquires kernel rtnl_lock and blocks in D-state if a USB RNDIS link hangs."""
        out = {}
        try:
            with open("/proc/net/route", "r", encoding="utf-8", errors="replace") as f:
                next(f, None)
                for line in f:
                    parts = line.split()
                    if len(parts) >= 8 and parts[2] == "00000000" and parts[7].upper() == "00FFFFFF":
                        d = int(parts[1], 16)
                        prefix = f"{d & 0xff}.{(d >> 8) & 0xff}.{(d >> 16) & 0xff}"
                        out[prefix] = parts[0]
        except Exception:
            pass
        return out

    def net_rate(self, iface):
        try:
            base = f"/sys/class/net/{iface}/statistics/"
            rx = int(open(base + "rx_bytes").read())
            tx = int(open(base + "tx_bytes").read())
        except Exception:
            return None, None
        now = time.time()
        prev = self.prev_net.get(iface)
        self.prev_net[iface] = (now, rx, tx)
        if not prev or now <= prev[0]:
            return None, None
        dt = now - prev[0]
        # host rx = phone -> host, host tx = host -> phone
        return round((rx - prev[1]) / dt / 1024, 1), round((tx - prev[2]) / dt / 1024, 1)

    def listening_ports(self):
        """Read listening TCP ports directly from /proc/net/tcp{,6} without forking pgrep/ss."""
        ports = set()
        for p in ("/proc/net/tcp", "/proc/net/tcp6"):
            try:
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    next(f, None)
                    for line in f:
                        cols = line.split()
                        if len(cols) >= 4 and cols[3] == "0A":
                            ports.add(int(cols[1].rsplit(":", 1)[-1], 16))
            except Exception:
                pass
        return ports

    # ---------- host ----------
    def host_stats(self):
        cpu_pct = None
        try:
            vals = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
            total, idle = sum(vals), vals[3] + vals[4]
            if self.prev_host_cpu and total > self.prev_host_cpu[0]:
                cpu_pct = round(100.0 * (1 - (idle - self.prev_host_cpu[1]) / (total - self.prev_host_cpu[0])), 1)
            self.prev_host_cpu = (total, idle)
        except Exception:
            pass
        mem = {}
        try:
            for line in open("/proc/meminfo"):
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = int(v.split()[0])
        except Exception:
            pass
        power_w = None
        try:
            import glob
            for p in glob.glob("/sys/class/hwmon/hwmon*/power1_input"):
                val = int(open(p).read().strip())
                if val > 0:
                    power_w = round(val / 1e6, 1)
                    break
        except Exception:
            pass
        ports = self.listening_ports()
        return {
            "cpu_pct": cpu_pct,
            "power_w": power_w,
            "mem_total_kb": mem.get("MemTotal", 0),
            "mem_avail_kb": mem.get("MemAvailable", 0),
            "load": open("/proc/loadavg").read().split()[:3],
            "llama_server": BACKEND_PORT in ports,
            "proxy": PROXY_PORT in ports,
        }

    def rpc_order(self):
        try:
            for line in open(PRESET_FILE):
                if line.strip().startswith("rpc"):
                    eps = line.split("=", 1)[1].strip().split(",")
                    return [e.split(":")[0] for e in eps]
        except Exception:
            pass
        return []

    # ---------- server.log ----------
    RE_SPAWN = re.compile(r"spawning server instance with name=(\S+)\s+on port\s+(\d+)")
    RE_PP_LIVE = re.compile(r"prompt processing,\s*n_tokens =\s*(\d+),\s*progress =\s*([\d.]+),\s*t =\s*[\d.]+ s /\s*([\d.]+) tokens per second")
    RE_TG_LIVE = re.compile(r"n_gen =\s*(\d+),\s*tg =\s*([\d.]+) t/s,\s*tg_3s =\s*([\d.]+) t/s")
    RE_PROMPT = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second")
    RE_EVAL = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs).*?([\d.]+) tokens per second")
    RE_DRAFT = re.compile(r"draft acceptance = ([\d.]+)")
    RE_STOP = re.compile(r"stop processing:")
    RE_CHILD = re.compile(r"^\[(\d+)\]")

    def extract_model_by_port(self, models_json):
        mapping = dict(self.port_models)
        for m in (models_json or {}).get("data", []):
            args = (m.get("status") or {}).get("args") or []
            if "--port" in args:
                idx = args.index("--port")
                if idx + 1 < len(args) and args[idx + 1] != "0":
                    mapping[args[idx + 1]] = m.get("id")
        self.port_models.update(mapping)
        return mapping

    def resolve_model_name(self, key, model_by_port):
        if key in model_by_port:
            return model_by_port[key]
        if key in self.port_models:
            return self.port_models[key]
        return self.snapshot.get("loaded_model")

    def active_live_list(self):
        now = time.time()
        out = []
        for k, v in list(self.live_gen.items()):
            if now - v.get("ts", 0) > 120:
                self.live_gen.pop(k, None)
            else:
                out.append(dict(v))
        out.sort(key=lambda x: x.get("ts", 0), reverse=True)
        return out

    def tail_log(self, model_by_port):
        try:
            st = os.stat(SERVER_LOG)
        except Exception:
            return
        if self.log_inode != st.st_ino or st.st_size < self.log_offset:
            self.log_inode, self.log_offset = st.st_ino, 0
            self.live_gen.clear()
            self.pending.clear()
        if st.st_size == self.log_offset:
            return
        with open(SERVER_LOG, "r", errors="replace") as f:
            f.seek(self.log_offset)
            data = f.read()
            self.log_offset = f.tell()
        now = time.time()
        for line in data.splitlines():
            ms = self.RE_SPAWN.search(line)
            if ms:
                self.port_models[ms.group(2)] = ms.group(1)
                model_by_port[ms.group(2)] = ms.group(1)
                continue
            m = self.RE_CHILD.match(line)
            key = m.group(1) if m else "main"
            mname = self.resolve_model_name(key, model_by_port)

            mpl = self.RE_PP_LIVE.search(line)
            if mpl:
                self.live_gen[key] = {
                    "key": key,
                    "model": mname,
                    "phase": "pp",
                    "prompt_n": int(mpl.group(1)),
                    "progress": float(mpl.group(2)),
                    "pp_tps": float(mpl.group(3)),
                    "ts": now,
                }
                continue

            mtl = self.RE_TG_LIVE.search(line)
            if mtl:
                tg_avg = float(mtl.group(2))
                tg_3s = float(mtl.group(3))
                cur = self.live_gen.get(key, {})
                p_info = self.pending.get(key, {})
                cur.update({
                    "key": key,
                    "model": mname,
                    "phase": "tg",
                    "prompt_n": p_info.get("prompt_n", cur.get("prompt_n")),
                    "pp_tps": p_info.get("pp_tps", cur.get("pp_tps")),
                    "gen_n": int(mtl.group(1)),
                    "tg_tps": tg_avg,
                    "tg_3s_tps": tg_3s,
                    "ts": now,
                })
                self.live_gen[key] = cur
                self.tg_hist.append(round(tg_3s if tg_3s > 0 else tg_avg, 2))
                continue

            mp = self.RE_PROMPT.search(line)
            if mp:
                pp_n = int(mp.group(2))
                pp_s = float(mp.group(3))
                self.pending[key] = {"prompt_ms": float(mp.group(1)), "prompt_n": pp_n, "pp_tps": pp_s}
                if key in self.live_gen:
                    self.live_gen[key].update({"prompt_n": pp_n, "pp_tps": pp_s, "model": mname, "ts": now})
                continue
            md = self.RE_DRAFT.search(line)
            if md and key in self.pending:
                self.pending[key]["draft_accept"] = float(md.group(1))
                continue
            me = self.RE_EVAL.search(line)
            if me:
                rec = self.pending.pop(key, {})
                prev_live = self.live_gen.pop(key, {})
                if "prompt_n" not in rec and prev_live.get("prompt_n"):
                    rec["prompt_n"] = prev_live["prompt_n"]
                    rec["pp_tps"] = prev_live.get("pp_tps")
                tg_val = float(me.group(3))
                rec.update({"gen_ms": float(me.group(1)), "gen_n": int(me.group(2)),
                            "tg_tps": tg_val, "ts": now, "model": mname})
                self.requests.appendleft(rec)
                self.tg_hist.append(round(tg_val, 2))
                self.totals["gen_tokens"] += rec["gen_n"]
                self.totals["prompt_tokens"] += rec.get("prompt_n", 0)
                self.totals["requests"] += 1
                continue
            if self.RE_STOP.search(line):
                self.live_gen.pop(key, None)

    # ---------- main loop ----------
    def poll(self, poll_phones=True):
        if not poll_phones:
            return self.poll_local()
        serials = [l.split()[0] for l in sh(["adb", "devices"]).splitlines()[1:]
                   if l.strip().endswith("device")]
        results = {}
        threads = [threading.Thread(target=self.poll_phone, args=(s, results), daemon=True) for s in serials]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        ifaces = self.host_ifaces()
        order = self.rpc_order()
        with self.phone_lock:
            results_snap = {k: dict(v) for k, v in results.items()}
            static_snap = {k: dict(v) for k, v in self.static.items()}
        phones = []
        for serial in sorted(results_snap):
            ph = results_snap[serial]
            ph.update({k: v for k, v in static_snap.get(serial, {}).items() if k not in ("zc", "zg")})
            ph["label"] = mask(serial)
            prefix = ".".join(ph.get("ip", "").split(".")[:3])
            iface = ifaces.get(prefix)
            ph["host_iface"] = iface
            ph["net_up_kbs"], ph["net_down_kbs"] = self.net_rate(iface) if iface else (None, None)
            ph["rpc_index"] = order.index(ph["ip"]) if ph.get("ip") in order else None
            hist = self.phone_hist.setdefault(serial, {"cpu": deque(maxlen=HISTORY), "rss": deque(maxlen=HISTORY)})
            hist["cpu"].append(ph.get("cpu_pct") or 0)
            hist["rss"].append(round(ph.get("rss_kb", 0) / 1048576, 2))
            ph["hist_cpu"] = list(hist["cpu"])
            phones.append(ph)
            ph.pop("serial", None)
        phones.sort(key=lambda p: (p["rpc_index"] is None, p["rpc_index"] if p["rpc_index"] is not None else 99))

        models = http_json(f"http://127.0.0.1:{BACKEND_PORT}/v1/models") or {}
        model_list = [{"id": m.get("id"), "status": (m.get("status") or {}).get("value")}
                      for m in models.get("data", [])]
        loaded = [m["id"] for m in model_list if m["status"] == "loaded"]
        model_by_port = self.extract_model_by_port(models)
        proxy = http_json(f"http://127.0.0.1:{PROXY_PORT}/_proxy/stats") or {}
        with self.lock:
            host = {k: v for k, v in (self.snapshot.get("host") or {}).items() if k != "hist_cpu"}
            self.snapshot["loaded_model"] = loaded[0] if loaded else None
            self.snapshot["loaded_models"] = loaded
        self.tail_log(model_by_port)
        live_list = self.active_live_list() if (proxy.get("inflight") or 0) > 0 else []

        snap = {
            "ts": time.time(),
            "host": dict(host, hist_cpu=list(self.host_hist)),
            "phones": phones,
            "models": model_list,
            "loaded_model": loaded[0] if loaded else None,
            "loaded_models": loaded,
            "proxy": {k: proxy.get(k) for k in ("inflight", "total", "errors", "by_path", "started")},
            "recent_http": (proxy.get("recent") or [])[:15],
            "recent_gen": list(self.requests)[:30],
            "live_gen": live_list,
            "tg_hist": list(self.tg_hist),
            "totals": dict(self.totals),
            "cluster": {
                "phones_online": sum(1 for p in phones if p.get("online")),
                "rpc_running": sum(1 for p in phones if p.get("rpc_running")),
                "mem_total_kb": sum(p.get("mem_total_kb", 0) for p in phones),
                "mem_avail_kb": sum(p.get("mem_avail_kb", 0) for p in phones),
                "rss_kb": sum(p.get("rss_kb", 0) for p in phones),
            },
        }
        with self.lock:
            self.snapshot.update(snap)

    def poll_local(self):
        """Cheap tier: proxy stats, backend model status, log tail, host load. No adb."""
        models = http_json(f"http://127.0.0.1:{BACKEND_PORT}/v1/models") or {}
        loaded = [m.get("id") for m in models.get("data", []) if (m.get("status") or {}).get("value") == "loaded"]
        model_by_port = self.extract_model_by_port(models)
        proxy = http_json(f"http://127.0.0.1:{PROXY_PORT}/_proxy/stats") or {}
        with self.lock:
            self.snapshot["loaded_model"] = loaded[0] if loaded else None
            self.snapshot["loaded_models"] = loaded
        self.tail_log(model_by_port)
        live_list = self.active_live_list() if (proxy.get("inflight") or 0) > 0 else []
        host = self.host_stats()
        self.host_hist.append(host.get("cpu_pct") or 0)
        with self.lock:
            self.snapshot.update({
                "ts": time.time(),
                "host": dict(host, hist_cpu=list(self.host_hist)),
                "proxy": {k: proxy.get(k) for k in ("inflight", "total", "errors", "by_path", "started")},
                "recent_http": (proxy.get("recent") or [])[:15],
                "recent_gen": list(self.requests)[:30],
                "live_gen": live_list,
                "tg_hist": list(self.tg_hist),
                "totals": dict(self.totals),
            })
        return proxy

    def busy(self, proxy):
        if (proxy or {}).get("inflight"):
            return True
        recent = (proxy or {}).get("recent") or []
        last = max([r.get("ts", 0) + r.get("duration_s", 0) for r in recent[:1]] + [0])
        return time.time() - last < ACTIVE_HOLD_S

    def run(self):
        try:
            self.poll_local()
        except Exception:
            pass
        last_phone_poll = 0.0
        while True:
            viewer = ALWAYS_ON or (time.time() - self.last_view) < VIEWER_TIMEOUT_S
            if not viewer:
                # Nobody is watching: no adb traffic at all, phones can stay idle.
                self.mode = "paused"
                self.publish_meta(None)
                self.wake.wait(timeout=60)
                self.wake.clear()
                try:
                    self.poll_local()
                except Exception:
                    pass
                continue
            t0 = time.time()
            try:
                proxy = self.poll_local()
                self.mode = "active" if self.busy(proxy) else "idle"
                interval = POLL_ACTIVE_S if self.mode == "active" else POLL_IDLE_S
                if t0 - last_phone_poll >= interval:
                    self.poll(poll_phones=True)
                    last_phone_poll = time.time()
                self.publish_meta(interval)
            except Exception as e:
                with self.lock:
                    self.snapshot["error"] = str(e)
            # local tier is cheap; re-check every POLL_ACTIVE_S so we switch to fast mode quickly
            self.wake.wait(timeout=max(0.2, POLL_ACTIVE_S - (time.time() - t0)))
            self.wake.clear()

    def publish_meta(self, interval):
        now = time.time()
        with self.phone_lock:
            calls_min = sum(1 for t in self.adb_calls_window if now - t < 60)
            calls_tot = self.adb_calls
        with self.lock:
            self.snapshot["power"] = {
                "mode": self.mode, "phone_poll_s": interval, "slow_s": SLOW_S,
                "viewer_timeout_s": VIEWER_TIMEOUT_S, "adb_calls_last_min": calls_min,
                "adb_calls_total": calls_tot, "always_on": ALWAYS_ON,
            }


COLLECTOR = Collector()

HTML = r"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Android LLM Cluster</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#30363d;--fg:#e6edf3;--mut:#8b949e;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--acc:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 -apple-system,Segoe UI,Roboto,"Noto Sans TC",sans-serif}
header{display:flex;align-items:center;gap:16px;padding:14px 20px;border-bottom:1px solid var(--line)}
header h1{font-size:18px;margin:0}.dot{width:10px;height:10px;border-radius:50%;display:inline-block;margin-right:6px}
.wrap{padding:16px 20px;display:grid;gap:16px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi,.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi .v{font-size:22px;font-weight:600}.kpi .l,.mut{color:var(--mut);font-size:12px}
.phones{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
.ph h3{margin:0 0 6px;font-size:15px;display:flex;justify-content:space-between;align-items:center}
.tag{font-size:11px;padding:2px 7px;border-radius:999px;border:1px solid var(--line);color:var(--mut)}
.tag.on{color:var(--ok);border-color:var(--ok)}.tag.off{color:var(--bad);border-color:var(--bad)}
.row{display:flex;justify-content:space-between;margin:4px 0}
.bar{height:8px;background:#21262d;border-radius:4px;overflow:hidden;margin:3px 0 8px}
.bar>i{display:block;height:100%;background:var(--acc)}
canvas{width:100%;height:46px;display:block}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-weight:500}.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:900px){.two{grid-template-columns:1fr}}
</style></head><body>
<header><h1>📱 Android LLM Cluster</h1><span id="status" class="mut">loading…</span><span style="flex:1"></span><span id="clock" class="mut"></span></header>
<div class="wrap">
  <div class="kpis" id="kpis"></div>
  <div class="phones" id="phones"></div>
  <div class="two">
    <div class="card"><div class="row"><b>生成速度（最近請求）</b><span class="mut" id="tgTxt">—</span></div><canvas id="tgChart" style="height:120px"></canvas></div>
    <div class="card"><div class="row"><b>AMD 主機（只負責系統）</b><span class="mut" id="hostTxt"></span></div><canvas id="hostChart" style="height:120px"></canvas></div>
  </div>
  <div class="two">
    <div class="card"><b>最近生成</b><table><thead><tr><th>時間</th><th>模型</th><th>Prompt</th><th>生成</th><th>pp tok/s</th><th>tg tok/s</th><th>MTP</th></tr></thead><tbody id="gen"></tbody></table></div>
    <div class="card"><b>最近 API 請求</b><table><thead><tr><th>時間</th><th>來源</th><th>路徑</th><th>模型</th><th>狀態</th><th>耗時</th></tr></thead><tbody id="http"></tbody></table></div>
  </div>
</div>
<script>
const $=id=>document.getElementById(id);
const gb=kb=>(kb/1048576).toFixed(1);
const t=ts=>new Date(ts*1000).toLocaleTimeString();
const col=(v,w,b)=>v==null?'var(--mut)':v>=b?'var(--bad)':v>=w?'var(--warn)':'var(--ok)';
function spark(c,data,max,color,withLabels){const r=c.getBoundingClientRect(),d=devicePixelRatio||1;c.width=r.width*d;c.height=r.height*d;
 const g=c.getContext('2d');g.scale(d,d);g.clearRect(0,0,r.width,r.height);if(!data.length){
  if(withLabels){g.fillStyle='#8b949e';g.font='12px -apple-system,Segoe UI,sans-serif';g.fillText('尚無生成速度資料',12,r.height/2+4);}return;}
 const rawMax=Math.max(...data), m=max||Math.max(1,rawMax*1.15);
 const padL=withLabels?42:0, padT=withLabels?10:2, padB=withLabels?14:2, w=Math.max(10,r.width-padL-6), h=Math.max(10,r.height-padT-padB);
 if(withLabels){
  g.strokeStyle='#30363d';g.lineWidth=1;g.setLineDash([3,3]);
  [0,0.5,1].forEach(f=>{const y=padT+(1-f)*h;g.beginPath();g.moveTo(padL,y);g.lineTo(padL+w,y);g.stroke()});
  g.setLineDash([]);g.fillStyle='#8b949e';g.font='11px -apple-system,Segoe UI,monospace';g.textAlign='right';
  g.fillText(m.toFixed(1),padL-6,padT+4);g.fillText((m/2).toFixed(1),padL-6,padT+h/2+4);g.fillText('0',padL-6,padT+h+3);g.textAlign='left';
 }
 const pts=data.length===1?[[padL,padT+h-(data[0]/m)*h],[padL+w,padT+h-(data[0]/m)*h]]:
  data.map((v,i)=>[padL+i*(w/(data.length-1)),padT+h-(v/m)*h]);
 g.strokeStyle=color;g.fillStyle=color+'33';g.lineWidth=1.8;g.beginPath();
 pts.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y));g.stroke();
 g.lineTo(pts[pts.length-1][0],padT+h);g.lineTo(pts[0][0],padT+h);g.closePath();g.fill();
 if(withLabels){
  const [lx,ly]=pts[pts.length-1], lv=data[data.length-1];
  g.fillStyle=color;g.beginPath();g.arc(lx,ly,3.5,0,Math.PI*2);g.fill();
  const lbl=`${lv.toFixed(2)} tok/s`;g.font='bold 11px -apple-system,Segoe UI,monospace';
  const tw=g.measureText(lbl).width+10, bx=Math.max(padL+2,Math.min(lx-tw-6,padL+w-tw)), by=Math.max(padT+2,Math.min(ly-18,padT+h-18));
  g.fillStyle='#0d1117cc';g.strokeStyle=color;g.lineWidth=1;g.beginPath();if(g.roundRect)g.roundRect(bx,by,tw,16,4);else g.rect(bx,by,tw,16);g.fill();g.stroke();
  g.fillStyle='#e6edf3';g.fillText(lbl,bx+5,by+12);
 }}
function bar(p,c){return `<div class="bar"><i style="width:${Math.min(100,Math.max(0,p||0))}%;background:${c||'var(--acc)'}"></i></div>`}
async function tick(){
 let s;try{s=await (await fetch('stats.json',{cache:'no-store'})).json()}catch(e){$('status').textContent='dashboard 離線';return}
 $('clock').textContent=new Date().toLocaleString();
 const proxy=s.proxy||{}, host=s.host||{}, c=s.cluster||{}, totals=s.totals||{gen_tokens:0};
 const busy=(proxy.inflight||0)>0, live=(s.live_gen||[])[0]||null, last=(s.recent_gen||[])[0]||{};
 $('status').innerHTML=`<span class="dot" style="background:${host.llama_server?(busy?'var(--warn)':'var(--ok)'):'var(--bad)'}"></span>`+
   (host.llama_server?(busy?`生成中（${proxy.inflight} 個請求）`:'閒置'):'llama-server 未執行')+
   (s.power?` · <span class="mut">省電模式：${{active:'快速',idle:'慢速',paused:'暫停'}[s.power.mode]||s.power.mode}`+
     `${s.power.phone_poll_s?`（手機每 ${s.power.phone_poll_s}s）`:''} · adb ${s.power.adb_calls_last_min}/分</span>`:'');
 const lm=s.loaded_models&&s.loaded_models.length?s.loaded_models:(s.loaded_model?[s.loaded_model]:[]);
 const lmHtml=lm.length>1?`<span style="font-size:13px;line-height:1.35;display:block">${lm.join('<br>')}</span>`:(lm[0]||'—');
 const kpiTgLbl=live&&live.tg_tps?'即時生成 (進行中)':'上次生成';
 const curTps=live&&live.tg_tps?(live.tg_3s_tps||live.tg_tps):(last.tg_tps||0);
 const curMdl=(live&&live.model)||last.model||'';
 const kpiTgVal=curTps?`${curTps.toFixed(2)} tok/s`:'—';
 const kpiPpLbl=live&&live.phase==='pp'&&live.pp_tps?'即時 Prompt (進行中)':'上次 Prompt';
 const kpiPpVal=live&&live.pp_tps?`${live.pp_tps.toFixed(1)} tok/s`:(last.pp_tps?`${last.pp_tps.toFixed(1)} tok/s`:'—');
 const estPhoneW=/35b|glimmer/i.test(curMdl)?18.0:/26b/i.test(curMdl)?12.5:6.0;
 const hostBoardW=(host.power_w||22)+8.0;
 const effVal=curTps?`${(curTps/estPhoneW).toFixed(2)} tok/s/W`:'—';
 const effSub=curTps?`<div class="mut" style="font-size:11px;margin-top:2px">手機 ~${estPhoneW}W · 含主機 ${(curTps/(estPhoneW+hostBoardW)).toFixed(2)}</div>`:'';
 const liveTokAdd=live&&live.gen_n?live.gen_n:0;
 const k=[[`常駐模型 (${lm.length})`,lmHtml],["在線手機 / RPC",`${c.phones_online??0} / ${c.rpc_running??0}`],
  ["叢集記憶體使用",`${gb(c.rss_kb||0)} / ${gb(c.mem_total_kb||0)} GB`],["剩餘可用",`${gb(c.mem_avail_kb||0)} GB`],
  [kpiTgLbl,kpiTgVal],["能源效率 (tok/W)",effVal+effSub],[kpiPpLbl,kpiPpVal],
  ["累計生成 tokens",((totals.gen_tokens||0)+liveTokAdd).toLocaleString()],["API 請求 / 錯誤",`${proxy.total??0} / ${proxy.errors??0}`]];
 $('kpis').innerHTML=k.map(([l,v])=>`<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div></div>`).join('');
 $('phones').innerHTML=s.phones.map((p,i)=>{if(!p.online)return `<div class="card ph"><h3>${p.label}<span class="tag off">離線</span></h3></div>`;
  const memUsed=100*(1-p.mem_avail_kb/p.mem_total_kb);
  return `<div class="card ph"><h3><span>${p.rpc_index!=null?'RPC'+p.rpc_index+' · ':''}${p.model||''} <span class="mut">${p.label}</span></span>
   <span class="tag ${p.rpc_running?'on':'off'}">${p.rpc_running?(p.rpc_device||'RPC')+(p.rpc_threads?' -t '+p.rpc_threads:''):'RPC 停止'}</span></h3>
   <div class="mut">Android ${p.android||'?'} · ${p.soc||''} · ${p.ip||'無 RNDIS'}</div>
   <div class="row"><span>CPU</span><span>${p.cpu_pct??'—'}% · ${p.f_prime_mhz} / ${p.f_perf_mhz} MHz</span></div>${bar(p.cpu_pct,col(p.cpu_pct,70,95))}
   <canvas id="pc${i}"></canvas>
   <div class="row"><span>記憶體（模型 ${gb(p.rss_kb)} GB）</span><span>剩 ${gb(p.mem_avail_kb)} / ${gb(p.mem_total_kb)} GB</span></div>${bar(memUsed,col(memUsed,80,92))}
   <div class="row"><span>GPU</span><span>${p.gpu_busy??'—'}% · ${p.gpu_mhz} MHz</span></div>
   <div class="row"><span>溫度 CPU / GPU / 電池</span><span style="color:${col(p.cpu_temp,70,85)}">${p.cpu_temp??'—'}° / ${p.gpu_temp??'—'}° / ${p.batt_temp??'—'}°</span></div>
   <div class="row"><span>電量</span><span>${p.battery??'—'}% ${p.charging?'⚡':''}</span></div>
   <div class="row"><span>USB 流量 ↑手機→主機 / ↓主機→手機</span><span>${p.net_up_kbs??'—'} / ${p.net_down_kbs??'—'} KB/s</span></div></div>`}).join('');
 s.phones.forEach((p,i)=>{const c=$('pc'+i);if(c)spark(c,p.hist_cpu||[],100,'#58a6ff',false)});
 const reqTg=(s.recent_gen||[]).slice().reverse().map(r=>r.tg_tps||0).filter(v=>v>0);
 const histTg=(s.tg_hist||[]).filter(v=>v>0);
 const tgSeries=histTg.length>=reqTg.length?histTg:reqTg;
 spark($('tgChart'),tgSeries,0,'#3fb950',true);
 if(live&&live.tg_tps){
  const maxAll=Math.max(live.tg_3s_tps||0,live.tg_tps,...tgSeries);
  $('tgTxt').innerHTML=`<span style="color:var(--ok);font-weight:600">⚡ 即時 ${(live.tg_3s_tps||live.tg_tps).toFixed(2)} tok/s</span> · 本輪均 ${live.tg_tps.toFixed(2)}（已生 ${live.gen_n||0} tok）· 峰值 ${maxAll.toFixed(2)} tok/s`;
 }else if(live&&live.phase==='pp'){
  const prevTxt=reqTg.length?` · 上輪 tg ${reqTg[reqTg.length-1].toFixed(2)} tok/s`:'';
  $('tgTxt').innerHTML=`<span style="color:var(--warn);font-weight:600">⚡ Prompt 處理中 ${live.pp_tps?.toFixed(1)||'—'} tok/s（${Math.round((live.progress||0)*100)}%）</span>${prevTxt}`;
 }else if(reqTg.length){
  const latest=reqTg[reqTg.length-1], avg=reqTg.reduce((a,b)=>a+b,0)/reqTg.length, mx=Math.max(...reqTg);
  $('tgTxt').innerHTML=`<span style="color:var(--ok);font-weight:600">最新 ${latest.toFixed(2)} tok/s</span> · 平均 ${avg.toFixed(2)} · 最高 ${mx.toFixed(2)} tok/s（${reqTg.length} 筆）`;
 }else{
  $('tgTxt').textContent='尚無請求紀錄';
 }
 spark($('hostChart'),s.host.hist_cpu||[],100,'#d29922',false);
 $('hostTxt').textContent=`CPU ${s.host.cpu_pct??'—'}%${s.host.power_w!=null?` · APU ${s.host.power_w}W`:''} · RAM 剩 ${gb(s.host.mem_avail_kb)} / ${gb(s.host.mem_total_kb)} GB · load ${s.host.load.join(' ')}`;
 const liveRows=(s.live_gen||[]).map(r=>`<tr style="background:#3fb95014"><td><span style="color:var(--warn)">⚡ 進行中</span></td><td>${r.model||'—'}</td><td>${r.prompt_n??'—'}</td><td>${r.gen_n??'…'}</td>
   <td>${r.pp_tps?.toFixed(1)??'—'}</td><td><b style="color:var(--ok)">${r.tg_tps?`${(r.tg_3s_tps||r.tg_tps).toFixed(2)} (${r.tg_tps.toFixed(2)})`:'—'}</b></td><td>—</td></tr>`).join('');
 const doneRows=(s.recent_gen||[]).slice(0,12).map(r=>`<tr><td>${t(r.ts)}</td><td>${r.model||'—'}</td><td>${r.prompt_n??'—'}</td><td>${r.gen_n}</td>
   <td>${r.pp_tps?.toFixed(1)??'—'}</td><td><b>${r.tg_tps?.toFixed(2)}</b></td><td>${r.draft_accept!=null?(r.draft_accept*100).toFixed(0)+'%':'—'}</td></tr>`).join('');
 $('gen').innerHTML=(liveRows+doneRows)||'<tr><td colspan=7 class="mut">尚無資料</td></tr>';
 $('http').innerHTML=(s.recent_http||[]).slice(0,12).map(r=>`<tr><td>${t(r.ts)}</td><td>${r.client}</td><td>${r.path}</td><td>${r.model||'—'}</td>
   <td style="color:${r.status>=400||!r.status?'var(--bad)':'var(--ok)'}">${r.status||'—'}</td><td>${r.duration_s}s</td></tr>`).join('')||'<tr><td colspan=6 class="mut">尚無資料</td></tr>';
}
let timer=null;
function start(){if(!timer){tick();timer=setInterval(tick,2000)}}
function stop(){clearInterval(timer);timer=null;$('status').textContent='已暫停（分頁在背景，手機停止輪詢）'}
document.addEventListener('visibilitychange',()=>document.hidden?stop():start());
start();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype, head_only=False):
        raw = body.encode("utf-8") if isinstance(body, str) else body
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self):
        return self._route(head_only=True)

    def do_GET(self):
        return self._route(head_only=False)

    def _route(self, head_only=False):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, HTML, "text/html; charset=utf-8", head_only=head_only)
        if path == "/stats.json":
            COLLECTOR.viewed()
            with COLLECTOR.lock:
                data = json.dumps(COLLECTOR.snapshot, ensure_ascii=False)
            return self._send(200, data, "application/json; charset=utf-8", head_only=head_only)
        return self._send(404, "not found", "text/plain", head_only=head_only)


if __name__ == "__main__":
    threading.Thread(target=COLLECTOR.run, daemon=True).start()
    print(f"[dashboard] http://{LISTEN_HOST}:{LISTEN_PORT}/", flush=True)
    ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler).serve_forever()
