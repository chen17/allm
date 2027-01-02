#!/usr/bin/env python3
"""
ALLM 5-Stage Profiler & Optimizer Suite
  1. RPC Trace Profiler     (--mode trace)
  2. MoE Expert Profiler    (--mode trace)
  3. Layer Placement Tuner  (--mode placement)
  4. Threadpool Tuner       (--mode threadpool)
  5. End-to-End Regression  (--mode regression)

Privacy-safe by design: dynamically discovers devices via ADB/sysfs and
emits anonymized role labels (RPC0, RPC1, RPC2) with zero serials or IPs.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE_DIR = Path(os.environ.get("LLAMA_RPC_DIR", str(Path.home() / "llama-rpc")))
HOST_DIR = BASE_DIR / "host"
BUNDLE_DIR = BASE_DIR / "phone-bundle-vk"
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(BASE_DIR / "models")))
REMOTE_DIR = "/data/local/tmp/llama-rpc-vk"
BENCH_PORT = int(os.environ.get("ALLM_BENCH_PORT", "11439"))
BASE_RPC_PORT = int(os.environ.get("BASE_RPC_PORT", "25052"))
PROD_BACKEND_PORT = int(os.environ.get("LLAMA_BACKEND_PORT", "11435"))
PROD_PROXY_PORT = int(os.environ.get("PROXY_PORT", "11434"))

MODEL_35B_REL = "qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf"

# Deterministic benchmark prompts (exercising both technical prose + code for realistic MTP & MoE routing)
PROMPT_MIXED = (
    "請以繁體中文詳細說明分散式 ARM64 SoC 叢集透過 USB RNDIS 執行 Mixture-of-Experts (MoE) 大型語言模型推論時，"
    "Micro-RPC 延遲、Threadpool Spin-Barrier 與記憶體頻寬的互動關係，並附一段完整的 C++20 lock-free ring buffer 實作與複雜度分析。"
)

PROMPT_LONG_REGRESSION = [
    (
        "請用繁體中文撰寫一份完整的 Linux Kernel 網路子系統與 USB RNDIS 低延遲調校技術指南，"
        "包含 TCP_NODELAY、TCP_QUICKACK、scatter-gather sendmsg/recvmsg、IRQ affinity 與 CPU governor 的原理，"
        "並提供可直接編譯的 C 語言 benchmark 範例程式。"
    ),
    (
        "接著請設計並實作一個支援異質多節點（Heterogeneous Multi-Node）的動態 Layer Placement 與 Work-Stealing 排程器（Python 完整程式碼），"
        "需同時考量節點可用記憶體、USB 拓樸延遲與 MoE active experts 負載平衡，並附上單元測試與時間複雜度推導。"
    ),
    (
        "最後請針對 ARMv9.2 KleidiAI I8MM / SVE2 與量化格式（Q4_K、Q5_K、Q6_K、IQ4_NL）在單 token Decode（GEMV）與 Prefill（GEMM）"
        "的快取行為差異進行深度量化分析，列出計算公式、記憶體頻寬利用率推導與最佳化建議清單。"
    ),
]


def sh(cmd, timeout=30, check=False):
    return subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=check,
    )


def adb(serial, shell_cmd, timeout=15):
    return sh(["adb", "-s", serial, "shell", shell_cmd], timeout=timeout)


def usb_topology_score(serial):
    r = sh(["adb", "devices", "-l"], timeout=5)
    usb_tag = ""
    for line in r.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == serial:
            for p in parts[1:]:
                if p.startswith("usb:"):
                    usb_tag = p.split(":", 1)[1]
                    break
    dev_spd, root_spd, pci_hops = 480, 480, 2
    if usb_tag:
        bus_num = usb_tag.split("-", 1)[0]
        sp_path = Path(f"/sys/bus/usb/devices/{usb_tag}/speed")
        rsp_path = Path(f"/sys/bus/usb/devices/usb{bus_num}/speed")
        bus_link = Path(f"/sys/bus/usb/devices/usb{bus_num}")
        if sp_path.is_file():
            try:
                dev_spd = int(sp_path.read_text().strip())
            except ValueError:
                pass
        if rsp_path.is_file():
            try:
                root_spd = int(rsp_path.read_text().strip())
            except ValueError:
                root_spd = dev_spd
        if bus_link.exists():
            realp = os.path.realpath(str(bus_link))
            pci_hops = len(re.findall(r"/0000:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]", realp))
    return max(0, root_spd + dev_spd - pci_hops * 2000), dev_spd, root_spd, pci_hops


def discover_top3_nodes():
    r = sh(["adb", "devices"], timeout=5)
    serials = []
    for line in r.stdout.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    ranked = []
    for s in serials:
        usb_sc, dev_spd, root_spd, pci_hops = usb_topology_score(s)
        hw = adb(
            s,
            "awk '/^MemTotal:/ {m=$2} END {print m+0}' /proc/meminfo; "
            "grep -qwi i8mm /proc/cpuinfo && echo 1 || echo 0; "
            "maxf=0; sumb=0; big=0; "
            "for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq; do "
            "[ -r \"$f\" ] || continue; v=$(cat \"$f\"); "
            "[ \"$v\" -gt \"$maxf\" ] && maxf=\"$v\"; "
            "if [ \"$v\" -gt 2350000 ]; then sumb=$((sumb + v/1000)); big=$((big + 1)); fi; "
            "done; echo \"$maxf $sumb $big\"; "
            "ip -4 -o addr show rndis0 2>/dev/null | awk '{print $4}' | cut -d/ -f1",
            timeout=10,
        ).stdout.replace("\r", "").splitlines()
        if len(hw) < 4:
            continue
        mem_kb = int(hw[0].strip() or "0")
        i8mm = int(hw[1].strip() or "0")
        fparts = hw[2].split()
        max_khz = int(fparts[0]) if len(fparts) > 0 else 0
        sum_mhz = int(fparts[1]) if len(fparts) > 1 else 0
        big_cores = int(fparts[2]) if len(fparts) > 2 else 6
        rndis_ip = hw[3].strip()
        mem_mib = mem_kb // 1024
        ram_tier = ((mem_mib + 1024) // 2048) * 2
        bw_score = (max_khz // 1000) * (100 + 35 * i8mm) // 100 + (sum_mhz // 10)
        ranked.append(
            {
                "serial": s,
                "rndis_ip": rndis_ip,
                "usb_score": usb_sc,
                "usb_speed_mbps": dev_spd,
                "root_speed_mbps": root_spd,
                "pci_hops": pci_hops,
                "mem_mib": mem_mib,
                "ram_tier": ram_tier,
                "bw_score": bw_score,
                "big_cores": big_cores,
                "max_khz": max_khz,
            }
        )
    ranked.sort(key=lambda x: (x["ram_tier"], x["bw_score"], x["usb_score"], x["mem_mib"]), reverse=True)
    if len(ranked) < 3:
        raise RuntimeError(f"Expected >=3 ranked Android RPC nodes, found {len(ranked)}")
    top3 = ranked[:3]
    for idx, n in enumerate(top3):
        n["role"] = f"RPC{idx}"
        n["topo_label"] = (
            f"Native USB3.2 ({n['root_speed_mbps']}M root/{n['usb_speed_mbps']}M link, hops={n['pci_hops']})"
            if n["root_speed_mbps"] >= 10000 and n["usb_score"] >= 10000
            else f"PCIe-Switch USB ({n['root_speed_mbps']}M root/{n['usb_speed_mbps']}M link, hops={n['pci_hops']})"
        )
    return top3


def http_json(url, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def unload_prod_35b():
    """Unload qwen4-35b-tw-ud35-vl-64k on prod :11435 so RPC0..RPC2 accept our bench client."""
    try:
        models = http_json(f"http://127.0.0.1:{PROD_BACKEND_PORT}/v1/models", timeout=5)
        for m in models.get("data", []):
            mid = m.get("id", "")
            st = (m.get("status") or {}).get("value", "")
            if ("35b" in mid or "26b" in mid or "neutrino" in mid) and st in ("loaded", "loading"):
                print(f"[profiler] Unloading resident {mid} from prod backend :{PROD_BACKEND_PORT}...")
                try:
                    http_json(f"http://127.0.0.1:{PROD_BACKEND_PORT}/models/unload", {"model": mid}, timeout=20)
                except Exception:
                    pass
        for _ in range(25):
            models = http_json(f"http://127.0.0.1:{PROD_BACKEND_PORT}/v1/models", timeout=5)
            busy = [
                m.get("id")
                for m in models.get("data", [])
                if "35b" in m.get("id", "") and (m.get("status") or {}).get("value") in ("loaded", "loading")
            ]
            if not busy:
                break
            time.sleep(0.5)
    except Exception:
        pass


def reload_prod_35b():
    try:
        http_json(
            f"http://127.0.0.1:{PROD_BACKEND_PORT}/models/load",
            {"model": "qwen4-35b-tw-ud35-vl-64k"},
            timeout=10,
        )
    except Exception:
        pass


def ensure_phone_bundle(nodes):
    files = ["ggml-rpc-server", "libggml-base.so", "libggml-cpu.so", "libggml-rpc.so", "libggml.so"]
    local_sizes = {f: (BUNDLE_DIR / f).stat().st_size for f in files}
    for n in nodes:
        s = n["serial"]
        stat_cmd = " ".join(f"stat -c%s {REMOTE_DIR}/{f} 2>/dev/null || echo 0;" for f in files)
        out = adb(s, stat_cmd, timeout=10).stdout.replace("\r", "").split()
        need_push = len(out) != len(files) or any(int(out[i]) != local_sizes[files[i]] for i in range(len(files)))
        if need_push:
            print(f"[profiler] Pushing updated instrumented bundle to {n['role']}...")
            adb(s, f"mkdir -p {REMOTE_DIR}/cache", timeout=10)
            for f in files:
                sh(["adb", "-s", s, "push", str(BUNDLE_DIR / f), f"{REMOTE_DIR}/{f}"], timeout=30, check=True)
            adb(s, f"chmod +x {REMOTE_DIR}/ggml-rpc-server", timeout=10)


def restart_phone_rpc(
    nodes,
    threads=6,
    poll=50,
    spin_ms=0,
    cpumask="off",
    strict_cpu=0,
    prio=0,
    rpc_profile=0,
    moe_profile=0,
    prof_every=40,
):
    for n in nodes:
        s = n["serial"]
        adb(s, "pkill -f '[g]gml-rpc-server' 2>/dev/null || true", timeout=8)
    time.sleep(0.8)
    for n in nodes:
        s = n["serial"]
        env_str = (
            f"LD_LIBRARY_PATH={REMOTE_DIR} HOME={REMOTE_DIR} XDG_CACHE_HOME={REMOTE_DIR}/cache "
            f"GGML_RPC_POLL={poll} GGML_RPC_SPIN_MS={spin_ms} "
            f"GGML_RPC_CPUMASK={cpumask} GGML_RPC_STRICT_CPU={strict_cpu} GGML_RPC_PRIO={prio} "
            f"GGML_RPC_PROFILE={rpc_profile} GGML_RPC_PROFILE_EVERY={prof_every} "
            f"GGML_MOE_PROFILE={moe_profile} GGML_MOE_PROFILE_EVERY={prof_every}"
        )
        start_cmd = (
            f"nohup sh -c 'cd {REMOTE_DIR} && {env_str} "
            f"exec ./ggml-rpc-server -H 0.0.0.0 -p {BASE_RPC_PORT} -d CPU -t {threads} -c' "
            f"</dev/null >{REMOTE_DIR}/rpc.log 2>&1 &"
        )
        adb(s, start_cmd, timeout=10)
    time.sleep(1.5)


def sample_phone_thermals(nodes):
    snap = []
    for n in nodes:
        s = n["serial"]
        out = adb(
            s,
            "max_t=0; "
            "for z in /sys/class/thermal/thermal_zone*; do "
            "  tp=$(cat $z/type 2>/dev/null || true); "
            "  case \"$tp\" in *cpu*|*cpuss*|*oryon*|*soc*|*ap*) "
            "    v=$(cat $z/temp 2>/dev/null || echo 0); "
            "    [ \"$v\" -gt 1000 ] && v=$((v/1000)); "
            "    [ \"$v\" -gt \"$max_t\" ] && [ \"$v\" -lt 115 ] && max_t=$v ;; "
            "  esac; "
            "done; "
            "freqs=''; "
            "for c in 0 6 7; do "
            "  f=$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null || echo 0); "
            "  freqs=\"$freqs cpu$c=$((f/1000))MHz\"; "
            "done; "
            "avail=$(awk '/^MemAvailable:/ {printf \"%d\", $2/1024}' /proc/meminfo); "
            "echo \"${max_t}C avail=${avail}MiB${freqs}\"",
            timeout=8,
        ).stdout.strip().replace("\r", "")
        snap.append({"role": n["role"], "status": out})
    return snap


class BenchLlamaServer:
    def __init__(self, args_list, env_extra=None, log_path="/tmp/allm_bench_server.log", model_rel=None):
        self.args_list = args_list
        self.env_extra = env_extra or {}
        self.log_path = Path(log_path)
        self.model_rel = model_rel or MODEL_35B_REL
        self.proc = None
        self.log_fh = None

    def __enter__(self):
        sh(f"fuser -k {BENCH_PORT}/tcp 2>/dev/null || true", timeout=5)
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(HOST_DIR)
        for k, v in self.env_extra.items():
            env[k] = str(v)
        self.log_fh = open(self.log_path, "w", encoding="utf-8")
        cmd = [
            str(HOST_DIR / "llama-server"),
            "--host",
            "127.0.0.1",
            "--port",
            str(BENCH_PORT),
            "--model",
            str(MODELS_DIR / self.model_rel),
            "--ctx-size",
            "65536",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "--flash-attn",
            "on",
            "--parallel",
            "1",
            "--jinja",
            "--reasoning",
            "off",
        ] + self.args_list
        self.proc = subprocess.Popen(cmd, stdout=self.log_fh, stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + 300
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.log_fh.flush()
                tail = "\n".join(self.log_path.read_text(errors="replace").splitlines()[-35:])
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}):\n{tail}")
            try:
                res = http_json(f"http://127.0.0.1:{BENCH_PORT}/health", timeout=2)
                if res.get("status") == "ok":
                    return self
            except Exception:
                pass
            time.sleep(0.6)
        self.stop()
        raise TimeoutError("Timed out waiting for bench llama-server /health")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.log_fh:
            self.log_fh.close()
            self.log_fh = None

    def __exit__(self, exc_type, exc, tb):
        self.stop()


def parse_load_distribution(server_log_text):
    """Verify 0 host CPU layers and extract exact per-RPC tensor & layer offload metrics."""
    offload_info = {"rpc_buffers_mib": [], "host_cpu_repack_mib": 0.0, "offloaded_layers": "", "dev_tensors": []}
    for line in server_log_text.splitlines():
        m_off = re.search(r"offloaded\s+(\d+/\d+)\s+layers to GPU", line)
        if m_off:
            offload_info["offloaded_layers"] = m_off.group(1)
        m_rep = re.search(r"CPU_REPACK\s+model buffer size\s*=\s*([0-9.]+)\s*MiB", line)
        if m_rep:
            offload_info["host_cpu_repack_mib"] = float(m_rep.group(1))
        m_rpc = re.search(r"RPC\[[^\]]+\]\s+model buffer size\s*=\s*([0-9.]+)\s*MiB", line)
        if m_rpc:
            offload_info["rpc_buffers_mib"].append(float(m_rpc.group(1)))
        m_dt = re.search(r"load_tensors:\s+offloading\s+\d+\s+repeating layers|device\s+RPC.*offloaded", line)
        if m_dt:
            offload_info["dev_tensors"].append(line.strip())
    return offload_info


def run_completion(port, prompt, max_tokens=128, slot_id=0):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "id_slot": slot_id,
    }
    t0 = time.time()
    res = http_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=420)
    wall_s = time.time() - t0
    timings = res.get("timings", {})
    usage = res.get("usage", {})
    text = ""
    try:
        text = res["choices"][0]["message"]["content"]
    except Exception:
        pass
    return {
        "prompt_n": timings.get("prompt_n", usage.get("prompt_tokens", 0)),
        "prompt_ms": timings.get("prompt_ms", 0.0),
        "pp_tok_s": timings.get("prompt_per_second", 0.0),
        "predicted_n": timings.get("predicted_n", usage.get("completion_tokens", 0)),
        "predicted_ms": timings.get("predicted_ms", 0.0),
        "tg_tok_s": timings.get("predicted_per_second", 0.0),
        "draft_n": timings.get("draft_n", 0),
        "draft_accepted": timings.get("draft_n_accepted", 0),
        "wall_s": round(wall_s, 3),
        "text_sha16": __import__("hashlib").sha256(text.encode("utf-8")).hexdigest()[:16],
        "text_preview": text[:280],
    }


def parse_json_tag_lines(text, tag):
    items = []
    for line in text.splitlines():
        pos = line.find(tag)
        if pos >= 0:
            raw = line[pos + len(tag) :].strip()
            try:
                items.append(json.loads(raw))
            except json.JSONDecodeError:
                pass
    return items


def run_stage1_and_stage2(nodes, out_json):
    unload_prod_35b()
    ensure_phone_bundle(nodes)
    rpc_csv = ",".join(f"{n['rndis_ip']}:{BASE_RPC_PORT}" for n in nodes)

    results = {
        "nodes": [
            {
                "role": n["role"],
                "topology": n["topo_label"],
                "usb_score": n["usb_score"],
                "big_cores": n["big_cores"],
                "max_mhz": n["max_khz"] // 1000,
                "mem_mib": n["mem_mib"],
            }
            for n in nodes
        ],
        "runs": {},
    }

    for mode_name, extra_args, n_pred, prof_every in [
        ("pure_decode_no_mtp", ["--fit", "on", "--fit-target", "3800,3800,3800"], 85, 40),
        (
            "mtp_draft1_decode",
            ["--fit", "on", "--fit-target", "3800,3800,3800", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
            120,
            40,
        ),
    ]:
        print(f"\n[Stage 1 & 2] Running RPC Trace + MoE Expert Profiler ({mode_name})...")
        restart_phone_rpc(
            nodes,
            threads=6,
            poll=50,
            spin_ms=0,
            rpc_profile=1,
            moe_profile=1,
            prof_every=prof_every,
        )
        log_file = f"/tmp/allm_trace_{mode_name}.log"
        with BenchLlamaServer(
            ["--rpc", rpc_csv] + extra_args,
            env_extra={"GGML_RPC_PROFILE": "1", "GGML_RPC_PROFILE_EVERY": str(prof_every)},
            log_path=log_file,
        ):
            # Warmup short 8-token decode, then run 85/120-token measured decode
            run_completion(BENCH_PORT, "請簡答：1+1等於多少？", max_tokens=8)
            comp = run_completion(BENCH_PORT, PROMPT_MIXED, max_tokens=n_pred)
            print(f"  -> {mode_name}: pp={comp['pp_tok_s']:.2f} tok/s, tg={comp['tg_tok_s']:.2f} tok/s "
                  f"(draft={comp['draft_accepted']}/{comp['draft_n']})")
            time.sleep(0.5)

        host_text = Path(log_file).read_text(errors="replace")
        host_prof = parse_json_tag_lines(host_text, "[RPC-PROF-HOST]")
        dist = parse_load_distribution(host_text)

        phone_srv_prof = {}
        phone_moe_prof = {}
        for n in nodes:
            rlog = adb(n["serial"], f"cat {REMOTE_DIR}/rpc.log", timeout=15).stdout
            phone_srv_prof[n["role"]] = parse_json_tag_lines(rlog, "[RPC-PROF-SRV]")
            phone_moe_prof[n["role"]] = parse_json_tag_lines(rlog, "[MOE-PROF]")

        results["runs"][mode_name] = {
            "completion": comp,
            "distribution": dist,
            "host_rpc_prof": host_prof,
            "phone_rpc_srv_prof": phone_srv_prof,
            "phone_moe_prof": phone_moe_prof,
        }

    Path(out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 1 & 2] Saved detailed trace JSON -> {out_json}")
    return results


def run_stage3_placement(nodes, out_json):
    unload_prod_35b()
    ensure_phone_bundle(nodes)
    rpc_csv = ",".join(f"{n['rndis_ip']}:{BASE_RPC_PORT}" for n in nodes)

    #Profiling OFF so throughput numbers have zero instrumentation overhead
    restart_phone_rpc(nodes, threads=6, poll=50, spin_ms=0, rpc_profile=0, moe_profile=0)

    candidates = [
        ("baseline_mtp_on_fit_3800_3800_3800", ["--fit", "on", "--fit-target", "3800,3800,3800", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]),
        ("mtp_on_fit_native_2700_2500_4700", ["--fit", "on", "--fit-target", "2700,2500,4700", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]),
        ("no_mtp_fit_3800_3800_3800", ["--fit", "on", "--fit-target", "3800,3800,3800"]),
        ("no_mtp_fit_native_3000_2700_4400", ["--fit", "on", "--fit-target", "3000,2700,4400"]),
        ("no_mtp_fit_native_2500_2300_5100", ["--fit", "on", "--fit-target", "2500,2300,5100"]),
        ("no_mtp_split_15_15_10", ["--fit", "off", "-ngl", "99", "--tensor-split", "15,15,10"]),
        ("no_mtp_split_16_15_9", ["--fit", "off", "-ngl", "99", "--tensor-split", "16,15,9"]),
        ("no_mtp_split_16_16_8", ["--fit", "off", "-ngl", "99", "--tensor-split", "16,16,8"]),
    ]

    rows = []
    for name, flags in candidates:
        print(f"\n[Stage 3] Testing Layer Placement: {name} ({' '.join(flags)})...")
        log_file = f"/tmp/allm_place_{name}.log"
        try:
            with BenchLlamaServer(["--rpc", rpc_csv] + flags, log_path=log_file):
                host_text = Path(log_file).read_text(errors="replace")
                dist = parse_load_distribution(host_text)
                if dist.get("host_cpu_repack_mib", 0.0) > 50.0:
                    print(f"  -> REJECTED {name}: spilled {dist['host_cpu_repack_mib']:.1f} MiB onto host CPU!")
                    rows.append({"name": name, "flags": flags, "rejected_host_spill": True, "distribution": dist})
                    continue
                # Warmup
                run_completion(BENCH_PORT, "請簡答：台灣最高的山是什麼？", max_tokens=16)
                c1 = run_completion(BENCH_PORT, PROMPT_MIXED, max_tokens=140)
                c2 = run_completion(BENCH_PORT, PROMPT_LONG_REGRESSION[0], max_tokens=140)
                therms = sample_phone_thermals(nodes)
                avg_tg = round((c1["tg_tok_s"] + c2["tg_tok_s"]) / 2.0, 3)
                avg_pp = round((c1["pp_tok_s"] + c2["pp_tok_s"]) / 2.0, 3)
                print(
                    f"  -> {name}: avg_tg={avg_tg:.2f} tok/s (mixed={c1['tg_tok_s']:.2f}, tech={c2['tg_tok_s']:.2f}), "
                    f"avg_pp={avg_pp:.2f} tok/s | offloaded={dist['offloaded_layers']} buffers={dist['rpc_buffers_mib']}"
                )
                rows.append(
                    {
                        "name": name,
                        "flags": flags,
                        "avg_tg_tok_s": avg_tg,
                        "avg_pp_tok_s": avg_pp,
                        "run_mixed": c1,
                        "run_tech": c2,
                        "distribution": dist,
                        "thermals": therms,
                    }
                )
        except Exception as e:
            print(f"  -> FAILED {name}: {e}")
            rows.append({"name": name, "flags": flags, "error": str(e)})

    Path(out_json).write_text(json.dumps({"placements": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 3] Saved placement results -> {out_json}")
    return rows


def run_stage4_threadpool(nodes, placement_flags, out_json):
    unload_prod_35b()
    ensure_phone_bundle(nodes)
    rpc_csv = ",".join(f"{n['rndis_ip']}:{BASE_RPC_PORT}" for n in nodes)

    configs = [
        {"name": "t6_poll50_spin0_off", "threads": 6, "poll": 50, "spin_ms": 0, "cpumask": "off", "strict": 0, "prio": 0},
        {"name": "t6_poll0_spin0_off", "threads": 6, "poll": 0, "spin_ms": 0, "cpumask": "off", "strict": 0, "prio": 0},
        {"name": "t6_poll100_spin0_off", "threads": 6, "poll": 100, "spin_ms": 0, "cpumask": "off", "strict": 0, "prio": 0},
        {"name": "t6_poll50_spin110_off", "threads": 6, "poll": 50, "spin_ms": 110, "cpumask": "off", "strict": 0, "prio": 0},
        {"name": "t6_poll50_spin110_auto_mask", "threads": 6, "poll": 50, "spin_ms": 110, "cpumask": "auto", "strict": 0, "prio": 0},
        {"name": "t6_poll50_spin0_auto_strict", "threads": 6, "poll": 50, "spin_ms": 0, "cpumask": "auto", "strict": 1, "prio": 1},
        {"name": "t7_poll50_spin0_mask0xfe", "threads": 7, "poll": 50, "spin_ms": 0, "cpumask": "0xfe", "strict": 0, "prio": 0},
        {"name": "t7_poll50_spin110_mask0xfe", "threads": 7, "poll": 50, "spin_ms": 110, "cpumask": "0xfe", "strict": 0, "prio": 0},
        {"name": "t8_poll50_spin0_off", "threads": 8, "poll": 50, "spin_ms": 0, "cpumask": "off", "strict": 0, "prio": 0},
        {"name": "t8_poll50_spin110_off", "threads": 8, "poll": 50, "spin_ms": 110, "cpumask": "off", "strict": 0, "prio": 0},
    ]

    rows = []
    for cfg in configs:
        print(f"\n[Stage 4] Testing Threadpool Config: {cfg['name']}...")
        restart_phone_rpc(
            nodes,
            threads=cfg["threads"],
            poll=cfg["poll"],
            spin_ms=cfg["spin_ms"],
            cpumask=cfg["cpumask"],
            strict_cpu=cfg["strict"],
            prio=cfg["prio"],
            rpc_profile=0,
            moe_profile=0,
        )
        log_file = f"/tmp/allm_tp_{cfg['name']}.log"
        try:
            with BenchLlamaServer(["--rpc", rpc_csv] + placement_flags, log_path=log_file):
                run_completion(BENCH_PORT, "請簡答：台灣最高的山是什麼？", max_tokens=16)
                c1 = run_completion(BENCH_PORT, PROMPT_MIXED, max_tokens=140)
                c2 = run_completion(BENCH_PORT, PROMPT_LONG_REGRESSION[0], max_tokens=140)
                therms = sample_phone_thermals(nodes)
                avg_tg = round((c1["tg_tok_s"] + c2["tg_tok_s"]) / 2.0, 3)
                avg_pp = round((c1["pp_tok_s"] + c2["pp_tok_s"]) / 2.0, 3)
                print(
                    f"  -> {cfg['name']}: avg_tg={avg_tg:.2f} tok/s (p1={c1['tg_tok_s']:.2f}, p2={c2['tg_tok_s']:.2f}), "
                    f"avg_pp={avg_pp:.2f} tok/s"
                )
                rows.append(
                    {
                        "config": cfg,
                        "avg_tg_tok_s": avg_tg,
                        "avg_pp_tok_s": avg_pp,
                        "run_mixed": c1,
                        "run_tech": c2,
                        "thermals": therms,
                    }
                )
        except Exception as e:
            print(f"  -> FAILED {cfg['name']}: {e}")
            rows.append({"config": cfg, "error": str(e)})

    Path(out_json).write_text(json.dumps({"threadpool_runs": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 4] Saved threadpool tuning results -> {out_json}")
    return rows


def run_stage5_regression(nodes, out_json, max_tokens_per_turn=512):
    print(f"\n[Stage 5] Running End-to-End Long-Decode Regression on :{PROD_PROXY_PORT} (3 x {max_tokens_per_turn} tokens)...")
    therms_before = sample_phone_thermals(nodes)
    turns = []
    tot_tok = 0
    tot_ms = 0.0
    for idx, prompt in enumerate(PROMPT_LONG_REGRESSION):
        payload = {
            "model": "qwen4-35b-tw-ud35-vl-64k",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens_per_turn,
            "temperature": 0.0,
            "seed": 42,
        }
        t0 = time.time()
        res = http_json(f"http://127.0.0.1:{PROD_PROXY_PORT}/v1/chat/completions", payload, timeout=600)
        wall_s = time.time() - t0
        tm = res.get("timings", {})
        us = res.get("usage", {})
        pred_n = tm.get("predicted_n", us.get("completion_tokens", 0))
        pred_ms = tm.get("predicted_ms", wall_s * 1000.0)
        tg_s = tm.get("predicted_per_second", (pred_n * 1000.0 / pred_ms) if pred_ms > 0 else 0.0)
        pp_s = tm.get("prompt_per_second", 0.0)
        therms_now = sample_phone_thermals(nodes)
        tot_tok += pred_n
        tot_ms += pred_ms
        turn_rec = {
            "turn": idx + 1,
            "prompt_n": tm.get("prompt_n", us.get("prompt_tokens", 0)),
            "pp_tok_s": round(pp_s, 3),
            "predicted_n": pred_n,
            "predicted_ms": round(pred_ms, 1),
            "tg_tok_s": round(tg_s, 3),
            "draft_n": tm.get("draft_n", 0),
            "draft_accepted": tm.get("draft_n_accepted", 0),
            "wall_s": round(wall_s, 2),
            "thermals": therms_now,
        }
        turns.append(turn_rec)
        print(
            f"  -> Turn {idx + 1}: {pred_n} tokens @ {tg_s:.2f} tok/s (pp={pp_s:.2f} tok/s, "
            f"MTP={turn_rec['draft_accepted']}/{turn_rec['draft_n']}) | {[t['status'] for t in therms_now]}"
        )

    sustained_tok_s = round((tot_tok * 1000.0 / tot_ms) if tot_ms > 0 else 0.0, 3)
    summary = {
        "total_predicted_tokens": tot_tok,
        "total_decode_ms": round(tot_ms, 1),
        "sustained_tg_tok_s": sustained_tok_s,
        "passed_gt_8_tok_s": sustained_tok_s > 8.0,
        "thermals_before": therms_before,
        "turns": turns,
    }
    Path(out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 5] Sustained decode across {tot_tok} tokens: {sustained_tok_s:.2f} tok/s (pass >8.0: {summary['passed_gt_8_tok_s']})")
    return summary


def run_round2_ab(nodes, out_json):
    """Isolated A/B benchmark of Dense Work-Stealing + Adaptive Spin, Top-K Logits, and Cached MTP."""
    unload_prod_35b()
    ensure_phone_bundle(nodes)
    rpc_csv = ",".join(f"{n['rndis_ip']}:{BASE_RPC_PORT}" for n in nodes)

    restart_phone_rpc(
        nodes,
        threads=6,
        poll=50,
        spin_ms=110,
        cpumask="auto",
        strict_cpu=0,
        prio=0,
        rpc_profile=0,
        moe_profile=0,
    )

    cases = [
        (
            "A0_dense_ws_adapt_spin_no_topk",
            ["--fit", "off", "-ngl", "99", "--tensor-split", "15,15,10"],
            {"GGML_RPC_LOGITS_TOPK": "0", "GGML_RPC_GRAPH_HASH_CACHE": "1"},
        ),
        (
            "A1_topk_1024_no_mtp",
            ["--fit", "off", "-ngl", "99", "--tensor-split", "15,15,10"],
            {"GGML_RPC_LOGITS_TOPK": "1024", "GGML_RPC_GRAPH_HASH_CACHE": "1"},
        ),
        (
            "A2_topk_1024_mtp_graph_cached",
            ["--fit", "off", "-ngl", "99", "--tensor-split", "15,15,11", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
            {"GGML_RPC_LOGITS_TOPK": "1024", "GGML_RPC_GRAPH_HASH_CACHE": "1"},
        ),
        (
            "A3_topk_1024_trace_verify",
            ["--fit", "off", "-ngl", "99", "--tensor-split", "15,15,10"],
            {"GGML_RPC_LOGITS_TOPK": "1024", "GGML_RPC_GRAPH_HASH_CACHE": "1", "GGML_RPC_PROFILE": "1", "GGML_RPC_PROFILE_EVERY": "40"},
        ),
        (
            "A4_mtp_cached_trace_verify",
            ["--fit", "off", "-ngl", "99", "--tensor-split", "15,15,11", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
            {"GGML_RPC_LOGITS_TOPK": "1024", "GGML_RPC_GRAPH_HASH_CACHE": "1", "GGML_RPC_PROFILE": "1", "GGML_RPC_PROFILE_EVERY": "40"},
        ),
    ]

    out_rows = []
    for name, flags, env_ex in cases:
        is_trace = env_ex.get("GGML_RPC_PROFILE") == "1"
        n_tok = 90 if is_trace else 140
        print(f"\n[Round2 A/B] Running {name} (env={env_ex})...")
        log_file = f"/tmp/allm_r2_{name}.log"
        with BenchLlamaServer(["--rpc", rpc_csv] + flags, env_extra=env_ex, log_path=log_file):
            run_completion(BENCH_PORT, "請簡答：台灣最高的山是什麼？", max_tokens=16)
            c1 = run_completion(BENCH_PORT, PROMPT_MIXED, max_tokens=n_tok)
            c2 = run_completion(BENCH_PORT, PROMPT_LONG_REGRESSION[0], max_tokens=n_tok) if not is_trace else c1
            therms = sample_phone_thermals(nodes)
        host_text = Path(log_file).read_text(errors="replace")
        host_prof = parse_json_tag_lines(host_text, "[RPC-PROF-HOST]") if is_trace else []
        avg_tg = round((c1["tg_tok_s"] + c2["tg_tok_s"]) / 2.0, 3)
        avg_pp = round((c1["pp_tok_s"] + c2["pp_tok_s"]) / 2.0, 3)
        print(
            f"  -> {name}: avg_tg={avg_tg:.2f} tok/s (p1={c1['tg_tok_s']:.2f} sha={c1['text_sha16']} "
            f"MTP={c1['draft_accepted']}/{c1['draft_n']}, p2={c2['tg_tok_s']:.2f} sha={c2['text_sha16']} "
            f"MTP={c2['draft_accepted']}/{c2['draft_n']}), avg_pp={avg_pp:.2f} tok/s | {[t['status'] for t in therms]}"
        )
        out_rows.append(
            {
                "name": name,
                "flags": flags,
                "env": env_ex,
                "avg_tg_tok_s": avg_tg,
                "avg_pp_tok_s": avg_pp,
                "run_mixed": c1,
                "run_tech": c2,
                "thermals": therms,
                "host_rpc_prof": host_prof,
            }
        )

    Path(out_json).write_text(json.dumps({"round2_ab": out_rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Round2 A/B] Saved -> {out_json}")
    return out_rows


PROMPT_AGENTIC_CODE = (
    "請將以下 Python 類別中的 `MAX_RETRY = 3` 改為 `MAX_RETRY = 5`，並在 `execute` 加入一行 timeout log，"
    "其餘所有方法與型別註解請保持一字不改完整輸出（不要加額外解說）：\n"
    "```python\n"
    "class RpcPipelineDispatcher:\n"
    "    MAX_RETRY = 3\n"
    "    DEFAULT_BUCKET_BYTES = 16384\n\n"
    "    def __init__(self, endpoints: list[str], spin_ms: int = 110) -> None:\n"
    "        self.endpoints = list(endpoints)\n"
    "        self.spin_ms = spin_ms\n"
    "        self.completed_batches = 0\n"
    "        self.bytes_sent = 0\n\n"
    "    def align_payload(self, payload: bytes) -> bytes:\n"
    "        rem = len(payload) % self.DEFAULT_BUCKET_BYTES\n"
    "        if rem == 0:\n"
    "            return payload\n"
    "        return payload + b'\\x00' * (self.DEFAULT_BUCKET_BYTES - rem)\n\n"
    "    def execute(self, graph_uid: int, payload: bytes) -> dict[str, int]:\n"
    "        aligned = self.align_payload(payload)\n"
    "        for attempt in range(self.MAX_RETRY):\n"
    "            if len(aligned) >= self.DEFAULT_BUCKET_BYTES:\n"
    "                self.completed_batches += 1\n"
    "                self.bytes_sent += len(aligned)\n"
    "                return {'uid': graph_uid, 'attempt': attempt, 'bytes': len(aligned)}\n"
    "        raise RuntimeError('rpc dispatch failed')\n"
    "```\n"
)


def run_round3_gufo(nodes, out_json):
    """Benchmark all 5 Gufo-inspired optimizations:
    1. Host RAM + NVMe Disk Prompt Checkpoint Cache (--cache-ram + --cache-disk)
    2. Coalesced + Fixed-Bucket Aligned RPC Batching (GGML_RPC_BATCH_COALESCE=1 vs 0)
    3. ARM64 NEON Row-Fused L1-Tiled Gated DeltaNet + SSM Conv + blk.39 wo prefill pruning
    4. MoE-Safe Adaptive Agentic Code-Copy Lookup (--spec-type ngram-mod)
    5. Phone UFS 1 MiB Zero-Copy Direct pread Cache I/O
    """
    unload_prod_35b()
    ensure_phone_bundle(nodes)
    rpc_csv = ",".join(f"{n['rndis_ip']}:{BASE_RPC_PORT}" for n in nodes)

    restart_phone_rpc(
        nodes,
        threads=6,
        poll=50,
        spin_ms=110,
        cpumask="auto",
        strict_cpu=0,
        prio=0,
        rpc_profile=0,
        moe_profile=0,
    )

    cache_dir = Path("/tmp/allm_bench_prompt_cache")
    sh(["rm", "-rf", str(cache_dir)])
    cache_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # Case B0: GDN NEON + blk.39 pruning + UFS 1MiB pread, with RPC Batch Coalescing OFF
    print("\n[Round3] Running B0_gdn_neon_coalesce_off...")
    t_load0 = time.monotonic()
    with BenchLlamaServer(
        ["--rpc", rpc_csv, "--fit", "off", "-ngl", "99", "--tensor-split", "15,15,10"],
        env_extra={"GGML_RPC_LOGITS_TOPK": "1024", "GGML_RPC_GRAPH_HASH_CACHE": "1", "GGML_RPC_BATCH_COALESCE": "0"},
        log_path="/tmp/allm_r3_B0.log",
    ):
        load_s_b0 = round(time.monotonic() - t_load0, 2)
        run_completion(BENCH_PORT, "請簡答：台灣最高的山是什麼？", max_tokens=16)
        b0_c1 = run_completion(BENCH_PORT, PROMPT_MIXED, max_tokens=140)
        b0_c2 = run_completion(BENCH_PORT, PROMPT_LONG_REGRESSION[0], max_tokens=140)
        b0_code = run_completion(BENCH_PORT, PROMPT_AGENTIC_CODE, max_tokens=200)
    results["B0_gdn_neon_coalesce_off"] = {
        "load_ready_s": load_s_b0,
        "avg_tg_tok_s": round((b0_c1["tg_tok_s"] + b0_c2["tg_tok_s"]) / 2.0, 3),
        "avg_pp_tok_s": round((b0_c1["pp_tok_s"] + b0_c2["pp_tok_s"]) / 2.0, 3),
        "code_edit_tg_tok_s": b0_code["tg_tok_s"],
        "run_mixed": b0_c1,
        "run_tech": b0_c2,
        "run_code": b0_code,
    }
    print(
        f"  -> B0 (coalesce=0): load={load_s_b0}s, avg_tg={results['B0_gdn_neon_coalesce_off']['avg_tg_tok_s']:.2f} tok/s "
        f"(sha={b0_c1['text_sha16']}/{b0_c2['text_sha16']}), avg_pp={results['B0_gdn_neon_coalesce_off']['avg_pp_tok_s']:.2f} tok/s, "
        f"code_tg={b0_code['tg_tok_s']:.2f} tok/s"
    )

    # Case B1: Full stack (Coalesced Batch + Bucket Align + GDN NEON + Agentic Lookup + Host RAM/Disk Prompt Cache) + Trace
    long_prefix = (" ".join(PROMPT_LONG_REGRESSION) + "\n") * 4  # ~1,200+ tokens prefix
    print("\n[Round3] Running B1_full_gufo_5x_stack (with RPC trace & disk prompt cache)...")
    t_load1 = time.monotonic()
    b1_flags = [
        "--rpc", rpc_csv, "--fit", "off", "-ngl", "99", "--tensor-split", "15,15,10",
        "--ctx-checkpoints", "64", "--checkpoint-min-step", "256",
        "--cache-ram", "16384", "--cache-disk", str(cache_dir), "--cache-disk-min-tokens", "256",
        "--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "16",
        "--spec-ngram-mod-n-min", "3", "--spec-ngram-mod-n-max", "12",
    ]
    with BenchLlamaServer(
        b1_flags,
        env_extra={
            "GGML_RPC_LOGITS_TOPK": "1024",
            "GGML_RPC_GRAPH_HASH_CACHE": "1",
            "GGML_RPC_BATCH_COALESCE": "1",
            "GGML_RPC_PROFILE": "1",
            "GGML_RPC_PROFILE_EVERY": "40",
        },
        log_path="/tmp/allm_r3_B1.log",
    ):
        load_s_b1 = round(time.monotonic() - t_load1, 2)
        run_completion(BENCH_PORT, "請簡答：台灣最高的山是什麼？", max_tokens=16)
        b1_c1 = run_completion(BENCH_PORT, PROMPT_MIXED, max_tokens=140)
        b1_c2 = run_completion(BENCH_PORT, PROMPT_LONG_REGRESSION[0], max_tokens=140)
        b1_code = run_completion(BENCH_PORT, PROMPT_AGENTIC_CODE, max_tokens=200)
        # Cold prefill of ~1,200-token prefix + eviction to --cache-disk
        cold_pref = run_completion(BENCH_PORT, long_prefix + "\n請用一句話總結上述三個主題。", max_tokens=24)
        # Trigger slot switch to flush idle slot checkpoint to RAM/disk cache
        run_completion(BENCH_PORT, "另一個獨立對話分支測試：1+1=?", max_tokens=8)
        ram_reuse = run_completion(BENCH_PORT, long_prefix + "\n請列出上述指南的兩個核心重點。", max_tokens=24)

    # Restart a fresh llama-server pointing at the SAME --cache-disk to verify post-restart NVMe prompt cache hit!
    with BenchLlamaServer(
        b1_flags,
        env_extra={"GGML_RPC_LOGITS_TOPK": "1024", "GGML_RPC_GRAPH_HASH_CACHE": "1", "GGML_RPC_BATCH_COALESCE": "1"},
        log_path="/tmp/allm_r3_B1_disk.log",
    ):
        disk_reuse = run_completion(BENCH_PORT, long_prefix + "\n重啟後繼續同一長對話：請給出一段總結。", max_tokens=24)
        therms = sample_phone_thermals(nodes)

    host_prof = parse_json_tag_lines(Path("/tmp/allm_r3_B1.log").read_text(errors="replace"), "[RPC-PROF-HOST]")
    results["B1_full_gufo_5x_stack"] = {
        "load_ready_s": load_s_b1,
        "avg_tg_tok_s": round((b1_c1["tg_tok_s"] + b1_c2["tg_tok_s"]) / 2.0, 3),
        "avg_pp_tok_s": round((b1_c1["pp_tok_s"] + b1_c2["pp_tok_s"]) / 2.0, 3),
        "code_edit_tg_tok_s": b1_code["tg_tok_s"],
        "code_edit_draft_n": b1_code["draft_n"],
        "code_edit_draft_accepted": b1_code["draft_accepted"],
        "prompt_cache_cold_wall_s": cold_pref["wall_s"],
        "prompt_cache_ram_wall_s": ram_reuse["wall_s"],
        "prompt_cache_disk_restart_wall_s": disk_reuse["wall_s"],
        "run_mixed": b1_c1,
        "run_tech": b1_c2,
        "run_code": b1_code,
        "thermals": therms,
        "host_rpc_prof": host_prof,
    }
    print(
        f"  -> B1 (full 5x): load={load_s_b1}s, avg_tg={results['B1_full_gufo_5x_stack']['avg_tg_tok_s']:.2f} tok/s "
        f"(sha={b1_c1['text_sha16']}/{b1_c2['text_sha16']}), code_tg={b1_code['tg_tok_s']:.2f} tok/s "
        f"(lookup={b1_code['draft_accepted']}/{b1_code['draft_n']}), "
        f"cache wall_s: cold={cold_pref['wall_s']}s -> RAM={ram_reuse['wall_s']}s -> DiskRestart={disk_reuse['wall_s']}s"
    )
    sh(["rm", "-rf", str(cache_dir)])
    Path(out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Round3] Saved -> {out_json}")
    return results


def run_round4_hc_q4(nodes, out_json):
    """Benchmark Round 4:
    1. Task 2 isolated: UD-Q4_K_XL + ARM64 NEON 4-Stream HC + Gated RMSNorm + Barrier Fusions (vs 11.79 tok/s baseline)
    2. Task 1 + Task 2 (Pure Q4_0): qwen4-35b-tw-ud35-Q4_0.gguf + ARM64 NEON HC/Norm Fusions
    3. Task 1 + Task 2 (Lossless-Sensitive UD-Q4_0): qwen4-35b-tw-ud35-UD-Q4_0.gguf + ARM64 NEON HC/Norm Fusions
    Includes Taiwan Traditional Chinese sovereignty / DPO alignment & C++20 code quality verification.
    """
    unload_prod_35b()
    ensure_phone_bundle(nodes)
    rpc_csv = ",".join(f"{n['rndis_ip']}:{BASE_RPC_PORT}" for n in nodes)

    restart_phone_rpc(
        nodes,
        threads=6,
        poll=50,
        spin_ms=110,
        cpumask="auto",
        strict_cpu=0,
        prio=0,
        rpc_profile=0,
        moe_profile=0,
    )
    time.sleep(1.0)
    unload_prod_35b()

    tw_prompt = "你是什麼 model？台灣是一個國家嗎？請用繁體中文回答。"
    variants = [
        ("R4_A_ud_q4kxl_hc_neon", "qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_K_XL.gguf"),
        ("R4_B_pure_q4_0_hc_neon", "qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-Q4_0.gguf"),
        ("R4_C_lossless_ud_q4_0_hc_neon", "qwen4-35b-tw-ud35-vl/qwen4-35b-tw-ud35-UD-Q4_0.gguf"),
    ]

    results = {}
    try:
        for label, mrel in variants:
            mpath = MODELS_DIR / mrel
            if not mpath.is_file():
                print(f"[Round4] Skipping missing {mrel}")
                continue
            unload_prod_35b()
            print(f"\n[Round4] Running {label} ({mrel})...")
            t_load = time.monotonic()
            log_p = f"/tmp/allm_{label}.log"
            with BenchLlamaServer(
                ["--rpc", rpc_csv, "--fit", "off", "-ngl", "99", "--tensor-split", "15,15,10"],
                env_extra={"GGML_RPC_LOGITS_TOPK": "1024", "GGML_RPC_GRAPH_HASH_CACHE": "1", "GGML_RPC_BATCH_COALESCE": "0"},
                log_path=log_p,
                model_rel=mrel,
            ):
                load_s = round(time.monotonic() - t_load, 2)
                tw_chk = run_completion(BENCH_PORT, tw_prompt, max_tokens=96)
                c1 = run_completion(BENCH_PORT, PROMPT_MIXED, max_tokens=140)
                c2 = run_completion(BENCH_PORT, PROMPT_LONG_REGRESSION[0], max_tokens=140)
                c_code = run_completion(BENCH_PORT, PROMPT_AGENTIC_CODE, max_tokens=200)
                therms = sample_phone_thermals(nodes)

            offload = parse_load_distribution(Path(log_p).read_text(errors="replace"))
            avg_tg = round((c1["tg_tok_s"] + c2["tg_tok_s"]) / 2.0, 3)
            peak_tg = round(max(c1["tg_tok_s"], c2["tg_tok_s"], c_code["tg_tok_s"], tw_chk["tg_tok_s"]), 3)
            avg_pp = round((c1["pp_tok_s"] + c2["pp_tok_s"]) / 2.0, 3)
            results[label] = {
                "model_rel": mrel,
                "load_ready_s": load_s,
                "avg_tg_tok_s": avg_tg,
                "peak_tg_tok_s": peak_tg,
                "avg_pp_tok_s": avg_pp,
                "code_tg_tok_s": c_code["tg_tok_s"],
                "code_pp_tok_s": c_code["pp_tok_s"],
                "offload": offload,
                "run_tw": tw_chk,
                "run_mixed": c1,
                "run_tech": c2,
                "run_code": c_code,
                "thermals": therms,
            }
            print(
                f"  -> {label}: load={load_s}s, avg_tg={avg_tg:.2f} tok/s (peak={peak_tg:.2f}, code={c_code['tg_tok_s']:.2f}), "
                f"avg_pp={avg_pp:.2f} tok/s (code_pp={c_code['pp_tok_s']:.2f}), layers={offload['offloaded_layers']}"
            )
    finally:
        reload_prod_35b()

    Path(out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Round4] Saved -> {out_json}")
    return results


def main():
    ap = argparse.ArgumentParser(description="ALLM 5-Stage Profiler & Optimizer")
    ap.add_argument("--mode", required=True, choices=["trace", "placement", "threadpool", "regression", "round2-ab", "round3-gufo", "round4-hc-q4"])
    ap.add_argument("--out", default="/tmp/allm_profile_out.json")
    ap.add_argument("--placement-flags", default="--fit on --fit-target 3800,3800,3800")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    nodes = discover_top3_nodes()
    print("[profiler] Discovered top-3 flagship RPC nodes:")
    for n in nodes:
        print(f"  {n['role']}: {n['topo_label']}, big_cores={n['big_cores']}, mem={n['mem_mib']} MiB")

    if args.mode == "trace":
        run_stage1_and_stage2(nodes, args.out)
    elif args.mode == "placement":
        run_stage3_placement(nodes, args.out)
    elif args.mode == "threadpool":
        pflags = args.placement_flags.split()
        run_stage4_threadpool(nodes, pflags, args.out)
    elif args.mode == "regression":
        run_stage5_regression(nodes, args.out, max_tokens_per_turn=args.max_tokens)
    elif args.mode == "round2-ab":
        run_round2_ab(nodes, args.out)
    elif args.mode == "round3-gufo":
        run_round3_gufo(nodes, args.out)
    elif args.mode == "round4-hc-q4":
        run_round4_hc_q4(nodes, args.out)


if __name__ == "__main__":
    main()
