#!/usr/bin/env python3
"""Benchmark speculative decoding configs against a temporary llama-server.
Usage: spec_bench.py <rpc_csv> <label>=<extra args> ...
"""
import json, os, shlex, signal, subprocess, sys, time, urllib.request

HOST_DIR = os.path.expanduser("~/llama-rpc/host")
MODELS = os.path.expanduser("~/llama-rpc/models")
PORT = 11436
PROMPT = "請用繁體中文依序列出台灣的六個直轄市，每個城市寫兩句介紹，包含地理位置與一項代表性特色。"

def post(payload, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def wait_health(proc, timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False

def run(label, base_args, extra):
    log_path = os.path.expanduser(f"~/llama-rpc/bench/{label}.log")
    cmd = [f"{HOST_DIR}/llama-server", "--host", "127.0.0.1", "--port", str(PORT)] + base_args + shlex.split(extra)
    env = dict(os.environ, LD_LIBRARY_PATH=HOST_DIR)
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t_load = time.time()
    try:
        if not wait_health(proc):
            tail = open(log_path).read()[-1500:]
            print(f"[{label}] FAILED to start\n{tail}", flush=True)
            return None
        load_s = time.time() - t_load
        common = {"model": "x", "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}
        post({**common, "messages": [{"role": "user", "content": "你好"}], "max_tokens": 8})
        results = []
        for _ in range(2):
            d = post({**common, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 200})
            t = d.get("timings", {})
            results.append(t)
        best = max(results, key=lambda t: t.get("predicted_per_second", 0))
        out = {
            "label": label,
            "load_s": round(load_s, 1),
            "pp_tps": round(best.get("prompt_per_second", 0), 2),
            "tg_tps": round(best.get("predicted_per_second", 0), 2),
            "tokens": best.get("predicted_n"),
            "draft_n": best.get("draft_n"),
            "draft_accepted": best.get("draft_n_accepted"),
        }
        print(json.dumps(out, ensure_ascii=False), flush=True)
        return out
    except Exception as e:
        print(f"[{label}] ERROR {e}\n{open(log_path).read()[-1500:]}", flush=True)
        return None
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(3)

if __name__ == "__main__":
    rpc = sys.argv[1]
    model = sys.argv[2]
    base = ["-m", f"{MODELS}/{model}", "--rpc", rpc, "-ngl", "99", "-fa", "on", "-c", "8192",
            "--jinja", "--reasoning", "off", "-np", "1"]
    for spec in sys.argv[3:]:
        label, extra = spec.split("=", 1)
        run(label, base, extra)
