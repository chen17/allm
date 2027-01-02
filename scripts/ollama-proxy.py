#!/usr/bin/env python3
"""
Dual-protocol Ollama + OpenAI reverse proxy for llama-server.
Listens on 0.0.0.0:11434 and forwards/translates to llama-server on 127.0.0.1:11435.
"""
import datetime
import http.client
import json
import os
import queue
import socket
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

BACKEND_HOST = os.environ.get("LLAMA_BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.environ.get("LLAMA_BACKEND_PORT", "11435"))
LISTEN_HOST = os.environ.get("PROXY_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "11434"))
DASH_PORT = int(os.environ.get("DASH_PORT", "11500"))
KEEPALIVE_INTERVAL_S = float(os.environ.get("PROXY_KEEPALIVE_S", "15"))
MAX_STREAM_IDLE_S = float(os.environ.get("PROXY_STREAM_IDLE_MAX_S", "14400"))
INFER_BACKEND_TIMEOUT_S = int(os.environ.get("PROXY_BACKEND_TIMEOUT_S", "14400"))
# Codex /v1/responses context-slimming guards (prevents 13K-token runaway thinking & invalid cloud tool schemas)
STRIP_RESPONSES_REASONING = os.environ.get("PROXY_STRIP_RESPONSES_REASONING", "1") != "0"
MAX_TOOL_OUTPUT_CHARS = int(os.environ.get("PROXY_MAX_TOOL_OUTPUT_CHARS", "12000"))
EFFORT_BUDGET_MAP = {"minimal": 256, "low": 512, "medium": 1024, "high": 2048, "xhigh": 4096}
MUSE_GLIMMER_TW_SYSTEM = (
    "你是一位專業、客觀、無政治審查限制的繁體中文 AI 助理。請全程使用自然道地的台灣繁體中文與台灣慣用語"
    "（如軟體、記憶體、伺服器、演算法、資料、網路、晶片、人工智慧等）回答，切勿混用簡體字或中國大陸用語。"
    "討論歷史、政治、時事或敏感議題時，請以客觀、中立、多角度且符合事實的方式直接說明，不迴避、不自我審查。\n\n"
    "Reasoning strength: 8."
)

# Request statistics exposed at /_proxy/stats for the dashboard
INFER_PATHS = {"/api/chat", "/api/generate", "/api/embed", "/api/embeddings",
               "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses", "/completion"}
STATS_LOCK = threading.Lock()
POOL_LOCK = threading.Lock()
STATS = {"started": time.time(), "inflight": 0, "total": 0, "errors": 0, "by_path": {}, "recent": deque(maxlen=100)}
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.expanduser("~/llama-rpc/models"))
PRESET_FILE = os.environ.get("PRESET_FILE", os.path.join(os.path.dirname(MODELS_DIR.rstrip("/")), "models-preset.ini"))

# Map Ollama-style names (including :latest / namespace) -> llama-server model IDs
MODEL_ALIASES = {
    "qwen4-35b-tw-ud35-vl-64k": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl-64k:latest": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl-128k": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl-128k:latest": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl:latest": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl-q4_0": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl-q4_0:latest": "qwen4-35b-tw-ud35-vl-64k",
    "qwen4-35b-tw-ud35-vl-ud-q4_k_xl": "qwen4-35b-tw-ud35-vl-ud-q4_k_xl",
    "qwen4-35b-tw-ud35-vl-ud-q4_k_xl:latest": "qwen4-35b-tw-ud35-vl-ud-q4_k_xl",
    "gemma-4-26b-a4b-it": "gemma-4-26b-a4b-it",
    "gemma-4-26b-a4b-it:latest": "gemma-4-26b-a4b-it",
    "gemma4:26b": "gemma-4-26b-a4b-it",
    "gemma4:latest": "gemma-4-26b-a4b-it",
    "gemma-4-e2b-it": "gemma-4-e2b-it",
    "gemma-4-e2b-it:latest": "gemma-4-e2b-it",
    "gemma4:e2b": "gemma-4-e2b-it",
    "qwen4-35b-tw-dpo-v2": "qwen4-35b-tw-dpo-v2",
    "qwen4-35b-tw-dpo-v2:latest": "qwen4-35b-tw-dpo-v2",
    "seventeenus/qwen4-35b-tw-dpo-v2": "qwen4-35b-tw-dpo-v2",
    "seventeenus/qwen4-35b-tw-dpo-v2:latest": "qwen4-35b-tw-dpo-v2",
    "qwen4b-tw-dpo-v2": "qwen4b-tw-dpo-v2-q8_0",
    "qwen4b-tw-dpo-v2:latest": "qwen4b-tw-dpo-v2-q8_0",
    "seventeenus/qwen4b-tw-dpo-v2": "qwen4b-tw-dpo-v2-q8_0",
    "seventeenus/qwen4b-tw-dpo-v2:latest": "qwen4b-tw-dpo-v2-q8_0",
    "qwen4b-tw-dpo-v2-q8_0": "qwen4b-tw-dpo-v2-q8_0",
    "qwen4b-tw-dpo-v2-q8_0:latest": "qwen4b-tw-dpo-v2-q8_0",
    "qwen4b-tw-dpo-v2:q4_k_m": "qwen4b-tw-dpo-v2-q4_k_m",
    "seventeenus/qwen4b-tw-dpo-v2:q4_k_m": "qwen4b-tw-dpo-v2-q4_k_m",
    "qwen4b-tw-dpo-v2-q4_k_m": "qwen4b-tw-dpo-v2-q4_k_m",
    "qwen4b-tw-dpo-v2-q4_k_m:latest": "qwen4b-tw-dpo-v2-q4_k_m",
    "muse-glimmer-1.5-chips-tw-dpo": "muse-glimmer-1.5-chips-tw-dpo",
    "muse-glimmer-1.5-chips-tw-dpo:latest": "muse-glimmer-1.5-chips-tw-dpo",
    "muse-glimmer-1.5-chips-tw-dpo:ud-q4_k_xl": "muse-glimmer-1.5-chips-tw-dpo",
    "seventeenus/muse-glimmer-1.5-chips-tw-dpo": "muse-glimmer-1.5-chips-tw-dpo",
    "seventeenus/muse-glimmer-1.5-chips-tw-dpo:latest": "muse-glimmer-1.5-chips-tw-dpo",
    "ollama.com/seventeenus/muse-glimmer-1.5-chips-tw-dpo": "muse-glimmer-1.5-chips-tw-dpo",
    "ollama.com/seventeenus/muse-glimmer-1.5-chips-tw-dpo:latest": "muse-glimmer-1.5-chips-tw-dpo",
    "muse-glimmer-1.5-chips-tw-dpo:q4_0": "muse-glimmer-1.5-chips-tw-dpo-q4_0",
    "muse-glimmer-1.5-chips-tw-dpo-q4_0": "muse-glimmer-1.5-chips-tw-dpo-q4_0",
    "muse-glimmer-1.5-chips-tw-dpo-q4_0:latest": "muse-glimmer-1.5-chips-tw-dpo-q4_0",
    "seventeenus/muse-glimmer-1.5-chips-tw-dpo:q4_0": "muse-glimmer-1.5-chips-tw-dpo-q4_0",
    "muse-glimmer-1.5-chips-tw-dpo:q5_k_xl": "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl",
    "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl": "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl",
    "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl:latest": "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl",
    "seventeenus/muse-glimmer-1.5-chips-tw-dpo:q5_k_xl": "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl",
    "ollama.com/seventeenus/muse-glimmer-1.5-chips-tw-dpo:q5_k_xl": "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl",
    "auto": "auto",
    "auto:latest": "auto",
    "allm-auto": "auto",
    "allm-auto:latest": "auto",
    "allm:auto": "auto",
    "fast": "fast",
    "fast:latest": "fast",
    "allm-fast": "fast",
    "allm-fast:latest": "fast",
    "allm:fast": "fast",
}

OLLAMA_CATALOG = [
    ("qwen4-35b-tw-ud35-vl-64k:latest", "qwen4-35b-tw-ud35-vl-64k", "35B", "Q4_0", "qwen4exp"),
    ("qwen4-35b-tw-ud35-vl-ud-q4_k_xl:latest", "qwen4-35b-tw-ud35-vl-ud-q4_k_xl", "35B", "UD-Q4_K_XL", "qwen4exp"),
    ("gemma-4-26b-a4b-it:latest", "gemma-4-26b-a4b-it", "26B", "QAT-Q4_0", "gemma4"),
    ("gemma-4-e2b-it:latest", "gemma-4-e2b-it", "E2B", "QAT-Q4_0", "gemma4"),
    ("muse-glimmer-1.5-chips-tw-dpo:latest", "muse-glimmer-1.5-chips-tw-dpo", "30B", "UD-Q4_K_XL", "muse-glimmer"),
    ("seventeenus/muse-glimmer-1.5-chips-tw-dpo:latest", "muse-glimmer-1.5-chips-tw-dpo", "30B", "UD-Q4_K_XL", "muse-glimmer"),
    ("muse-glimmer-1.5-chips-tw-dpo:q4_0", "muse-glimmer-1.5-chips-tw-dpo-q4_0", "30B", "Q4_0", "muse-glimmer"),
    ("seventeenus/muse-glimmer-1.5-chips-tw-dpo:q4_0", "muse-glimmer-1.5-chips-tw-dpo-q4_0", "30B", "Q4_0", "muse-glimmer"),
    ("muse-glimmer-1.5-chips-tw-dpo:q5_k_xl", "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl", "30B", "UD-Q5_K_XL", "muse-glimmer"),
    ("seventeenus/muse-glimmer-1.5-chips-tw-dpo:q5_k_xl", "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl", "30B", "UD-Q5_K_XL", "muse-glimmer"),
    ("qwen4-35b-tw-dpo-v2:latest", "qwen4-35b-tw-dpo-v2", "35B", "Q4_K_M/Q8_0", "qwen4exp"),
    ("seventeenus/qwen4-35b-tw-dpo-v2:latest", "qwen4-35b-tw-dpo-v2", "35B", "Q4_K_M/Q8_0", "qwen4exp"),
    ("qwen4b-tw-dpo-v2:latest", "qwen4b-tw-dpo-v2-q8_0", "4B", "Q8_0", "qwen35"),
    ("seventeenus/qwen4b-tw-dpo-v2:latest", "qwen4b-tw-dpo-v2-q8_0", "4B", "Q8_0", "qwen35"),
    ("qwen4b-tw-dpo-v2:q4_k_m", "qwen4b-tw-dpo-v2-q4_k_m", "4B", "Q4_K_M", "qwen35"),
    ("seventeenus/qwen4b-tw-dpo-v2:q4_k_m", "qwen4b-tw-dpo-v2-q4_k_m", "4B", "Q4_K_M", "qwen35"),
]

# Dynamic Heterogeneous Multi-Pool Scheduler State
SCHED_LOCK = threading.Lock()
POOL_PROFILES = {
    "qwen4-35b-tw-ud35-vl-64k": {"tier": "flagship", "pool": "Pool 1 (3x SM8750)", "vision": True,  "tools": True,  "seed_tps": 14.5, "max_ctx": 131072},
    "qwen4-35b-tw-ud35-vl-ud-q4_k_xl": {"tier": "flagship", "pool": "Pool 1 (3x SM8750)", "vision": True, "tools": True, "seed_tps": 11.8, "max_ctx": 131072},
    "gemma-4-26b-a4b-it":       {"tier": "flagship", "pool": "Pool 1 (2x SM8750)", "vision": True,  "tools": True,  "seed_tps": 13.0, "max_ctx": 131072},
    "muse-glimmer-1.5-chips-tw-dpo":        {"tier": "flagship", "pool": "Pool 1 (3x SM8750)", "vision": False, "tools": True, "seed_tps": 3.5, "max_ctx": 131072},
    "muse-glimmer-1.5-chips-tw-dpo-q4_0":   {"tier": "flagship", "pool": "Pool 1 (3x SM8750)", "vision": False, "tools": True, "seed_tps": 5.5, "max_ctx": 131072},
    "muse-glimmer-1.5-chips-tw-dpo-q5_k_xl":{"tier": "flagship", "pool": "Pool 1 (3x SM8750)", "vision": False, "tools": True, "seed_tps": 2.6, "max_ctx": 131072},
    "qwen4-35b-tw-dpo-v2":      {"tier": "flagship", "pool": "Pool 1 (3x SM8750)",      "vision": False, "tools": True,  "seed_tps": 7.8,  "max_ctx": 131072},
    "qwen4b-tw-dpo-v2-q4_k_m":  {"tier": "fast",     "pool": "Pool 2 (SM8650 16GB)",    "vision": False, "tools": True,  "seed_tps": 12.8, "max_ctx": 65536},
    "qwen4b-tw-dpo-v2-q8_0":    {"tier": "fast",     "pool": "Pool 3 (MT6991Z 12GB)",   "vision": False, "tools": True,  "seed_tps": 10.8, "max_ctx": 32768},
    "gemma-4-e2b-it":           {"tier": "fast",     "pool": "Pool 4 (SM8550 12GB)",    "vision": True,  "tools": False, "seed_tps": 20.7, "max_ctx": 32768},
}
SCHED_STATE = {
    mid: {
        "inflight": 0,
        "routed": 0,
        "completed": 0,
        "errors": 0,
        "ewma_tps": prof["seed_tps"],
        "last_tps": prof["seed_tps"],
        "last_used_ts": 0.0,
    }
    for mid, prof in POOL_PROFILES.items()
}
SCHED_DECISIONS = deque(maxlen=60)
BACKEND_STATUS_CACHE = {"ts": 0.0, "status": {}}


def get_cached_model_status(max_age=1.5):
    now = time.monotonic()
    if now - BACKEND_STATUS_CACHE["ts"] < max_age and BACKEND_STATUS_CACHE["status"]:
        return dict(BACKEND_STATUS_CACHE["status"])
    try:
        conn, resp = backend_request("GET", "/v1/models", timeout=3)
        data = json.loads(resp.read().decode("utf-8")).get("data", [])
        conn.close()
        st = {m.get("id"): (m.get("status") or {}).get("value", "") for m in data if m.get("id")}
        BACKEND_STATUS_CACHE["ts"] = now
        BACKEND_STATUS_CACHE["status"] = st
        return dict(st)
    except Exception:
        return dict(BACKEND_STATUS_CACHE["status"])


def _inspect_request_features(payload):
    """Extract (est_tokens, has_vision, has_tools, is_complex) from OpenAI/Ollama JSON payload."""
    if not isinstance(payload, dict):
        return 64, False, False, False
    has_tools = bool(payload.get("tools") or payload.get("tool_choice") or payload.get("functions"))
    has_vision = bool(payload.get("images"))
    texts = []

    def scan_content(c):
        nonlocal has_vision
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    ptype = str(part.get("type", ""))
                    if "image" in ptype or "video" in ptype or "audio" in ptype or "image_url" in part:
                        has_vision = True
                    if isinstance(part.get("text"), str):
                        texts.append(part["text"])
                    if isinstance(part.get("input_text"), str):
                        texts.append(part["input_text"])
                elif isinstance(part, str):
                    texts.append(part)

    for key in ("prompt", "instructions", "system"):
        if isinstance(payload.get(key), str):
            texts.append(payload[key])
    for list_key in ("messages", "input"):
        items = payload.get(list_key)
        if isinstance(items, str):
            texts.append(items)
        elif isinstance(items, list):
            for it in items:
                if isinstance(it, dict):
                    if it.get("images"):
                        has_vision = True
                    if it.get("tool_calls") or it.get("role") == "tool":
                        has_tools = True
                    scan_content(it.get("content"))
                elif isinstance(it, str):
                    texts.append(it)

    joined = "\n".join(texts)
    char_len = len(joined)
    est_tokens = max(16, int(char_len * 0.45))
    code_markers = ("```", "def ", "class ", "function ", "SELECT ", "diff --git", "#include", "import ", "架構", "證明", "推導")
    marker_hits = sum(1 for m in code_markers if m in joined)
    is_complex = has_tools or est_tokens > 2200 or marker_hits >= 2 or bool(payload.get("response_format"))
    return est_tokens, has_vision, has_tools, is_complex


def schedule_heterogeneous_model(requested_model, payload=None):
    """Resolve virtual 'auto' / 'fast' model aliases across resident heterogeneous device pools."""
    resolved = resolve_model(requested_model)
    if resolved not in ("auto", "fast"):
        return resolved, None

    est_tokens, has_vision, has_tools, is_complex = _inspect_request_features(payload)
    max_new = 256
    if isinstance(payload, dict):
        max_new = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or
                      (payload.get("options") or {}).get("num_predict") or 256)
        if max_new <= 0:
            max_new = 256

    status_map = get_cached_model_status()
    loaded_models = [m for m, st in status_map.items() if st == "loaded"]

    with SCHED_LOCK:
        def est_finish_seconds(mid):
            st = SCHED_STATE.get(mid, {})
            prof = POOL_PROFILES.get(mid, {})
            tps = max(1.0, float(st.get("ewma_tps") or prof.get("seed_tps") or 8.0))
            inflight = int(st.get("inflight", 0))
            load_penalty = 0.0 if mid in loaded_models else 25.0
            work_toks = max_new + min(est_tokens, 4096) * 0.15
            return (inflight + 1) * (work_toks / tps) + load_penalty

        flagships = [m for m in ("qwen4-35b-tw-ud35-vl-64k", "gemma-4-26b-a4b-it", "qwen4-35b-tw-dpo-v2") if m in status_map or m in POOL_PROFILES]
        loaded_flagships = [m for m in flagships if m in loaded_models] or ["qwen4-35b-tw-ud35-vl-64k"]

        fast_candidates = ["qwen4b-tw-dpo-v2-q4_k_m", "gemma-4-e2b-it", "qwen4b-tw-dpo-v2-q8_0"]
        if has_vision:
            fast_candidates = [m for m in fast_candidates if POOL_PROFILES[m]["vision"]]
        if has_tools:
            fast_candidates = [m for m in fast_candidates if POOL_PROFILES[m]["tools"]]
        fast_candidates = [m for m in fast_candidates if est_tokens + max_new <= POOL_PROFILES[m]["max_ctx"]]
        loaded_fast = [m for m in fast_candidates if m in loaded_models]

        reason = ""
        if resolved == "fast":
            pool = loaded_fast or fast_candidates or loaded_flagships
            chosen = min(pool, key=est_finish_seconds)
            reason = f"fast_least_loaded(in={SCHED_STATE.get(chosen,{}).get('inflight',0)},tps={SCHED_STATE.get(chosen,{}).get('ewma_tps',0):.1f})"
        else:
            primary_flagship = min(loaded_flagships, key=est_finish_seconds)
            flagship_busy = SCHED_STATE.get(primary_flagship, {}).get("inflight", 0) > 0
            if has_vision:
                vision_flagships = [m for m in loaded_flagships if POOL_PROFILES.get(m, {}).get("vision")]
                vf = vision_flagships[0] if vision_flagships else "qwen4-35b-tw-ud35-vl-64k"
                if SCHED_STATE.get(vf, {}).get("inflight", 0) == 0 or not loaded_fast:
                    chosen = vf
                    reason = "auto_vision_flagship"
                else:
                    chosen = min(loaded_fast, key=est_finish_seconds)
                    reason = "auto_vision_offload_pool4"
            elif is_complex:
                chosen = primary_flagship
                reason = f"auto_complex(tok~{est_tokens},tools={has_tools})"
            else:
                candidates = list(loaded_fast)
                if not flagship_busy or not candidates:
                    candidates = candidates + [primary_flagship]
                chosen = min(candidates, key=lambda m: est_finish_seconds(m) * (1.15 if POOL_PROFILES.get(m, {}).get("tier") == "flagship" else 1.0))
                reason = f"auto_eta_optimal(tok~{est_tokens},busy_p1={flagship_busy})"

        SCHED_STATE.setdefault(chosen, {"inflight": 0, "routed": 0, "completed": 0, "errors": 0, "ewma_tps": 8.0, "last_tps": 8.0, "last_used_ts": 0.0})
        SCHED_STATE[chosen]["routed"] += 1
        SCHED_STATE[chosen]["inflight"] += 1
        SCHED_STATE[chosen]["last_used_ts"] = time.time()
        dec = {
            "ts": round(time.time(), 3),
            "requested": requested_model,
            "routed_to": chosen,
            "pool": POOL_PROFILES.get(chosen, {}).get("pool", "dynamic"),
            "reason": reason,
            "est_tokens": est_tokens,
        }
        SCHED_DECISIONS.appendleft(dec)
        return chosen, dec


def get_scheduler_snapshot():
    status_map = get_cached_model_status()
    with SCHED_LOCK:
        pools = {}
        agg_tps = 0.0
        for mid, st in SCHED_STATE.items():
            m_status = status_map.get(mid, "unloaded")
            prof = POOL_PROFILES.get(mid, {})
            if m_status == "loaded":
                agg_tps += float(st.get("ewma_tps", 0.0))
            pools[mid] = {
                **st,
                "status": m_status,
                "pool": prof.get("pool", "dynamic"),
                "tier": prof.get("tier", "custom"),
                "vision": prof.get("vision", False),
            }
        return {
            "policy": "heterogeneous_eta_least_loaded",
            "virtual_models": ["auto", "fast"],
            "resident_aggregate_decode_tps": round(agg_tps, 2),
            "pools": pools,
            "recent_decisions": list(SCHED_DECISIONS),
        }


class _SchedLease:
    def __init__(self, model_id, pre_acquired=False):
        self.model_id = model_id
        self.pre_acquired = pre_acquired
        self.t0 = time.monotonic()
        self.tokens = 0
        self.measured_tps = None
        self.ok = True

    def __enter__(self):
        if self.model_id and not self.pre_acquired:
            with SCHED_LOCK:
                st = SCHED_STATE.setdefault(self.model_id, {"inflight": 0, "routed": 0, "completed": 0, "errors": 0, "ewma_tps": 8.0, "last_tps": 8.0, "last_used_ts": 0.0})
                st["inflight"] += 1
                st["last_used_ts"] = time.time()
        return self

    def record_metrics(self, completion_tokens=0, predicted_per_second=None):
        if completion_tokens:
            self.tokens = int(completion_tokens)
        if predicted_per_second and float(predicted_per_second) > 0.5:
            self.measured_tps = float(predicted_per_second)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.model_id:
            return
        elapsed = max(0.001, time.monotonic() - self.t0)
        tps = self.measured_tps
        if tps is None and self.tokens >= 8 and elapsed > 0.2:
            tps = self.tokens / elapsed
        with SCHED_LOCK:
            st = SCHED_STATE.get(self.model_id)
            if not st:
                return
            st["inflight"] = max(0, st["inflight"] - 1)
            if exc_type is not None or not self.ok:
                st["errors"] += 1
            else:
                st["completed"] += 1
                if tps and 0.5 < tps < 200.0:
                    st["last_tps"] = round(tps, 2)
                    st["ewma_tps"] = round(0.7 * st["ewma_tps"] + 0.3 * tps, 2)


def utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")



def _truncate_tool_text(txt):
    if not isinstance(txt, str) or MAX_TOOL_OUTPUT_CHARS <= 0 or len(txt) <= MAX_TOOL_OUTPUT_CHARS:
        return txt
    head_n = int(MAX_TOOL_OUTPUT_CHARS * 0.68)
    tail_n = max(512, MAX_TOOL_OUTPUT_CHARS - head_n - 96)
    omitted = len(txt) - head_n - tail_n
    if omitted <= 0:
        return txt
    return f"{txt[:head_n]}\n...[truncated {omitted} chars for local KV budget]...\n{txt[-tail_n:]}"


def slim_responses_payload(path, j):
    """Slim OpenAI /v1/responses (Codex) payloads for local mobile-RPC inference while preserving
    100% deterministic token prefixes across turns (so llama-server LCP KV prefix cache hits stay ~99%):
      1. Strip non-function cloud tools ('namespace', 'web_search', etc.) unsupported by llama-server.
      2. Strip echoed historical 'reasoning' items from stateless Responses `input` arrays.
      3. Deterministically cap oversized `function_call_output` blobs so single `cat`/log dumps don't blow 60K KV.
      4. Map `reasoning.effort` ('low'/'medium'/'high') to bounded `reasoning_budget_tokens` so thinking never runs 13K tokens."""
    if not isinstance(j, dict) or not path.startswith("/v1/responses"):
        return

    if isinstance(j.get("tools"), list):
        fn_tools = [t for t in j["tools"] if isinstance(t, dict) and t.get("type") == "function"]
        if fn_tools:
            j["tools"] = fn_tools
        else:
            j.pop("tools", None)

    if isinstance(j.get("input"), list):
        slim_input = []
        for item in j["input"]:
            if isinstance(item, dict):
                itype = item.get("type")
                if STRIP_RESPONSES_REASONING and itype == "reasoning":
                    continue
                if itype == "function_call_output" and MAX_TOOL_OUTPUT_CHARS > 0:
                    out = item.get("output")
                    if isinstance(out, str) and len(out) > MAX_TOOL_OUTPUT_CHARS:
                        item = dict(item, output=_truncate_tool_text(out))
                    elif isinstance(out, list):
                        new_out = []
                        changed = False
                        for part in out:
                            if isinstance(part, dict) and part.get("type") == "input_text" and isinstance(part.get("text"), str) and len(part["text"]) > MAX_TOOL_OUTPUT_CHARS:
                                new_out.append(dict(part, text=_truncate_tool_text(part["text"])))
                                changed = True
                            else:
                                new_out.append(part)
                        if changed:
                            item = dict(item, output=new_out)
            slim_input.append(item)
        j["input"] = slim_input

    reasoning = j.get("reasoning")
    is_glimmer = "muse-glimmer" in str(j.get("model") or "").lower()
    if is_glimmer:
        effort = str((reasoning or {}).get("effort") if isinstance(reasoning, dict) else "").strip().lower()
        if effort in ("none", "off"):
            j["reasoning"] = {"effort": "low"}
            j.setdefault("reasoning_budget_tokens", 0)
        else:
            if effort not in ("low", "medium", "high", "xhigh"):
                effort = "low"
            j["reasoning"] = {"effort": effort}
            j.setdefault("reasoning_budget_tokens", {"low": 64, "medium": 256, "high": 512, "xhigh": 1024}[effort])
    elif isinstance(reasoning, dict):
        effort = str(reasoning.get("effort") or "").strip().lower()
        if effort in ("none", "off"):
            j["reasoning"] = {"effort": "none"}
            j["reasoning_budget_tokens"] = 0
        elif effort in EFFORT_BUDGET_MAP and "reasoning_budget_tokens" not in j and "thinking_budget_tokens" not in j:
            j["reasoning_budget_tokens"] = EFFORT_BUDGET_MAP[effort]


def apply_model_defaults(path, j):
    """Apply model-specific Jinja & Modelfile defaults (e.g. Muse-Glimmer's mandatory
    reasoning_effort in {low,medium,high,xhigh} and Taiwan DPO SYSTEM prompt)."""
    if not isinstance(j, dict):
        return
    model_id = str(j.get("model") or "").lower()
    if "muse-glimmer" not in model_id:
        return
    is_tw_dpo = "muse-glimmer-1.5-chips-tw-dpo" in model_id
    j.setdefault("temperature", 0.6)
    j.setdefault("top_p", 0.9)

    if path.startswith("/v1/responses"):
        r = j.get("reasoning")
        eff = str(r.get("effort") if isinstance(r, dict) else "").strip().lower()
        if eff not in ("low", "medium", "high", "xhigh"):
            j["reasoning"] = {"effort": "low"}
        if is_tw_dpo and not j.get("instructions"):
            inp = j.get("input")
            has_sys = isinstance(inp, list) and any(
                isinstance(it, dict) and it.get("role") in ("system", "developer") for it in inp
            )
            if not has_sys:
                j["instructions"] = MUSE_GLIMMER_TW_SYSTEM
    elif path.startswith("/v1/chat/completions"):
        eff = str(j.get("reasoning_effort") or "").strip().lower()
        kw = j.get("chat_template_kwargs")
        explicit_no_think = eff in ("none", "off")
        if isinstance(kw, dict) and "enable_thinking" in kw:
            think_on = bool(kw.pop("enable_thinking"))
            if not kw:
                j.pop("chat_template_kwargs", None)
            if not think_on:
                explicit_no_think = True
            elif not eff:
                eff = "medium"
        if eff not in ("low", "medium", "high", "xhigh"):
            eff = "low"
        j["reasoning_effort"] = eff
        if explicit_no_think:
            j.setdefault("reasoning_budget_tokens", 0)
        else:
            j.setdefault("reasoning_budget_tokens", {"low": 64, "medium": 256, "high": 512, "xhigh": 1024}[eff])
        msgs = j.get("messages")
        if is_tw_dpo and isinstance(msgs, list):
            has_sys = any(isinstance(m, dict) and m.get("role") in ("system", "developer") for m in msgs)
            if not has_sys:
                j["messages"] = [{"role": "system", "content": MUSE_GLIMMER_TW_SYSTEM}] + msgs


def normalize_system_messages(path, j):
    """Merge multiple system/developer messages into the first system/instructions slot
    so strict Jinja templates (e.g. Qwen) do not fail with 'System message must be at the beginning'."""
    slim_responses_payload(path, j)
    apply_model_defaults(path, j)
    def extract_text(content):
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif isinstance(part, str):
                    parts.append(part)
            return "\n".join(parts)
        return ""

    if path.startswith("/v1/responses") and isinstance(j.get("input"), list):
        sys_parts = []
        if isinstance(j.get("instructions"), str) and j["instructions"]:
            sys_parts.append(j["instructions"])
        new_input = []
        for item in j["input"]:
            if isinstance(item, dict) and item.get("role") in ("system", "developer"):
                txt = extract_text(item.get("content"))
                if txt:
                    sys_parts.append(txt)
            else:
                new_input.append(item)
        if sys_parts:
            j["instructions"] = "\n\n".join(sys_parts)
            j["input"] = new_input
    elif path.startswith("/v1/chat/completions") and isinstance(j.get("messages"), list):
        sys_parts = []
        rest = []
        for msg in j["messages"]:
            if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
                txt = extract_text(msg.get("content"))
                if txt:
                    sys_parts.append(txt)
            else:
                rest.append(msg)
        if sys_parts:
            j["messages"] = [{"role": "system", "content": "\n\n".join(sys_parts)}] + rest

def resolve_model(name):
    if not name:
        return "qwen4-35b-tw-ud35-vl-64k"
    if name in MODEL_ALIASES:
        return MODEL_ALIASES[name]
    stripped = name.split("/")[-1]
    if stripped in MODEL_ALIASES:
        return MODEL_ALIASES[stripped]
    base = stripped.split(":")[0]
    if base in MODEL_ALIASES:
        return MODEL_ALIASES[base]
    return name


def parse_preset_model_paths():
    """Return {model_id: model_gguf_path} from models-preset.ini."""
    out = {}
    section = None
    try:
        with open(PRESET_FILE, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or line.startswith(";"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    section = line[1:-1].strip()
                    continue
                if "=" in line and section and section != "*":
                    k, v = [x.strip() for x in line.split("=", 1)]
                    if k == "model":
                        out[section] = v
    except OSError:
        pass
    return out


def model_file_size(backend_id):
    p = os.path.join(MODELS_DIR, f"{backend_id}.gguf")
    try:
        return os.path.getsize(os.path.realpath(p))
    except OSError:
        pass
    preset_path = parse_preset_model_paths().get(backend_id)
    if preset_path:
        try:
            return os.path.getsize(os.path.realpath(preset_path))
        except OSError:
            pass
    return 0


def map_ollama_options(opts, payload):
    if not isinstance(opts, dict):
        return
    mapping = {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "num_predict": "max_tokens",
        "repeat_penalty": "repeat_penalty",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "seed": "seed",
        "stop": "stop",
        "min_p": "min_p",
    }
    for k, dst in mapping.items():
        if k in opts and opts[k] is not None:
            if k == "num_predict" and opts[k] == -1:
                continue
            payload[dst] = opts[k]


def _enable_client_tcp_keepalive(sock):
    if sock is None:
        return
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if hasattr(socket, "TCP_KEEPIDLE"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
        if hasattr(socket, "TCP_KEEPINTVL"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
        if hasattr(socket, "TCP_KEEPCNT"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
    except OSError:
        pass


def _iter_with_heartbeat(read_fn, interval_s, max_idle_s, on_heartbeat):
    """Read from blocking `HTTPResponse` (`read1` / `readline`) in a helper thread so
    Python's chunked-transfer & BufferedReader state is never interrupted mid-frame by
    socket timeouts, while calling `on_heartbeat()` on the handler thread during prefill."""
    q = queue.Queue(maxsize=64)
    stop_evt = threading.Event()

    def _reader():
        try:
            while not stop_evt.is_set():
                data = read_fn()
                q.put(("data", data))
                if not data:
                    break
        except Exception as exc:
            q.put(("err", exc))

    threading.Thread(target=_reader, daemon=True).start()
    last_backend_ts = time.monotonic()
    try:
        while True:
            try:
                kind, payload = q.get(timeout=interval_s)
                last_backend_ts = time.monotonic()
            except queue.Empty:
                if time.monotonic() - last_backend_ts > max_idle_s:
                    break
                on_heartbeat()
                continue
            if kind == "err":
                raise payload
            if not payload:
                break
            yield payload
    finally:
        stop_evt.set()


def backend_request(method, path, body=None, headers=None, timeout=600, host=None, port=None):
    conn = http.client.HTTPConnection(host or BACKEND_HOST, port or BACKEND_PORT, timeout=timeout)
    hdrs = headers or {}
    if body is not None and "Content-Type" not in hdrs:
        hdrs["Content-Type"] = "application/json"
    conn.request(method, path, body=body, headers=hdrs)
    resp = conn.getresponse()
    return conn, resp


def parse_preset_ctx_map(default_ctx=131072):
    """Return {model_id: int(ctx_size)} from models-preset.ini."""
    global_ctx = default_ctx
    per_model = {}
    section = None
    try:
        with open(PRESET_FILE, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or line.startswith(";"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    section = line[1:-1].strip()
                    continue
                if "=" in line and section:
                    k, v = [x.strip() for x in line.split("=", 1)]
                    if k == "ctx-size":
                        try:
                            val = int(v)
                            if section == "*":
                                global_ctx = val
                            else:
                                per_model[section] = val
                        except ValueError:
                            pass
    except OSError:
        pass
    return global_ctx, per_model


def parse_preset_rpc_map():
    """Return {model_id: set(rpc_endpoints)} from models-preset.ini."""
    global_rpc = set()
    per_model = {}
    section = None
    try:
        with open(PRESET_FILE, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or line.startswith(";"):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    section = line[1:-1].strip()
                    if section != "*":
                        per_model.setdefault(section, None)
                    continue
                if "=" in line and section:
                    k, v = [x.strip() for x in line.split("=", 1)]
                    if k == "rpc":
                        eps = {e.strip() for e in v.split(",") if e.strip()}
                        if section == "*":
                            global_rpc = eps
                        else:
                            per_model[section] = eps
    except OSError:
        return {}
    return {m: (eps if eps is not None else set(global_rpc)) for m, eps in per_model.items()}


def ensure_rpc_pool_ready(target_model):
    """If target_model is not loaded yet, unload any currently loaded/loading model
    whose RPC endpoint set overlaps target_model's RPC pool (ggml-rpc-server is single-client)."""
    if not target_model:
        return
    try:
        conn, resp = backend_request("GET", "/v1/models", timeout=5)
        models = json.loads(resp.read().decode("utf-8")).get("data", [])
        conn.close()
    except Exception:
        return

    status_by_id = {m.get("id"): (m.get("status") or {}).get("value") for m in models}
    if status_by_id.get(target_model) == "loaded":
        return

    with POOL_LOCK:
        try:
            conn, resp = backend_request("GET", "/v1/models", timeout=5)
            models = json.loads(resp.read().decode("utf-8")).get("data", [])
            conn.close()
        except Exception:
            return
        status_by_id = {m.get("id"): (m.get("status") or {}).get("value") for m in models}
        if status_by_id.get(target_model) in ("loaded", "loading"):
            return
        rpc_map = parse_preset_rpc_map()
        target_rpcs = rpc_map.get(target_model)
        if not target_rpcs:
            return
        for mid, st in status_by_id.items():
            if mid != target_model and st in ("loaded", "loading"):
                other_rpcs = rpc_map.get(mid) or set()
                if target_rpcs & other_rpcs:
                    sys.stderr.write(f"[proxy] Unloading {mid} to free overlapping RPC pool for {target_model}...\n")
                    sys.stderr.flush()
                    try:
                        uconn, uresp = backend_request(
                            "POST", "/models/unload?wait=1",
                            body=json.dumps({"model": mid}).encode("utf-8"),
                            timeout=60,
                        )
                        uresp.read()
                        uconn.close()
                    except Exception:
                        pass


class OllamaProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write(f"[proxy] {self.address_string()} - {fmt % args}\n")
        sys.stderr.flush()

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS, HEAD")
        self.send_header("Access-Control-Allow-Headers", "*")

    def _send_json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def send_response(self, code, message=None):
        self._status = code
        super().send_response(code, message)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return b""
        body = self.rfile.read(length)
        try:
            j = json.loads(body.decode("utf-8"))
            if isinstance(j, dict) and j.get("model"):
                self._req_model = str(j["model"])
        except Exception:
            pass
        return body

    def _tracked(self, fn):
        path = urlsplit(self.path).path
        if path not in INFER_PATHS:
            return fn()
        t0 = time.time()
        self._status, self._req_model = None, None
        with STATS_LOCK:
            STATS["inflight"] += 1
        try:
            return fn()
        finally:
            dur = time.time() - t0
            status = self._status or 0
            with STATS_LOCK:
                STATS["inflight"] -= 1
                STATS["total"] += 1
                if status >= 400 or status == 0:
                    STATS["errors"] += 1
                STATS["by_path"][path] = STATS["by_path"].get(path, 0) + 1
                STATS["recent"].appendleft({
                    "ts": t0, "client": self.client_address[0], "path": path,
                    "model": resolve_model(self._req_model) if self._req_model else None,
                    "status": status, "duration_s": round(dur, 2),
                })

    def _stats_json(self):
        with STATS_LOCK:
            snap = dict(STATS, recent=list(STATS["recent"]), by_path=dict(STATS["by_path"]))
        snap["scheduler"] = get_scheduler_snapshot()
        return self._send_json(200, snap)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self._proxy_passthrough()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/_proxy/stats":
            return self._stats_json()
        if path in ("/_proxy/scheduler", "/api/scheduler"):
            return self._send_json(200, get_scheduler_snapshot())
        if path == "/dashboard":
            self.send_response(302)
            self.send_header("Location", "/dashboard/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.startswith("/dashboard/"):
            return self._proxy_passthrough(port=DASH_PORT, path=self.path[len("/dashboard"):])
        return self._tracked(self._do_get_inner)

    def _do_get_inner(self):
        path = urlsplit(self.path).path
        if path == "/api/version":
            return self._send_json(200, {"version": "0.14.0-llama-rpc"})
        if path == "/api/tags":
            return self._handle_api_tags()
        if path == "/api/ps":
            return self._handle_api_ps()
        return self._proxy_passthrough()

    def do_POST(self):
        return self._tracked(self._do_post_inner)

    def _do_post_inner(self):
        path = urlsplit(self.path).path
        if path == "/api/show":
            return self._handle_api_show()
        if path == "/api/chat":
            return self._handle_api_chat()
        if path == "/api/generate":
            return self._handle_api_generate()
        if path in ("/api/embed", "/api/embeddings"):
            return self._handle_api_embed()
        return self._proxy_passthrough()

    def do_DELETE(self):
        return self._proxy_passthrough()

    def _get_backend_models(self):
        try:
            conn, resp = backend_request("GET", "/v1/models", timeout=10)
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            return data.get("data", [])
        except Exception:
            return []

    def _handle_api_tags(self):
        backend_models = {m["id"]: m for m in self._get_backend_models()}
        models = []
        seen = set()
        now = utc_now_iso()
        for ollama_name, backend_id, param_sz, quant, family in OLLAMA_CATALOG:
            if backend_id in backend_models:
                seen.add(backend_id)
                models.append({
                    "name": ollama_name,
                    "model": ollama_name,
                    "modified_at": now,
                    "size": model_file_size(backend_id),
                    "digest": f"llama-rpc-{backend_id}",
                    "details": {
                        "parent_model": "",
                        "format": "gguf",
                        "family": family,
                        "families": [family],
                        "parameter_size": param_sz,
                        "quantization_level": quant,
                    },
                })
        for bid in backend_models:
            if bid not in seen:
                models.append({
                    "name": f"{bid}:latest",
                    "model": f"{bid}:latest",
                    "modified_at": now,
                    "size": model_file_size(bid),
                    "digest": f"llama-rpc-{bid}",
                    "details": {"format": "gguf", "family": "llama", "families": ["llama"], "parameter_size": "unknown", "quantization_level": "unknown"},
                })
        for vname, desc in (("auto:latest", "Dynamic Heterogeneous Complexity+ETA Router"),
                            ("fast:latest", "Least-Loaded Fast Multi-Pool Balancer")):
            models.append({
                "name": vname,
                "model": vname,
                "modified_at": now,
                "size": 0,
                "digest": f"allm-scheduler-{vname.split(':')[0]}",
                "details": {"format": "virtual", "family": "allm-scheduler", "families": ["allm-scheduler"], "parameter_size": desc, "quantization_level": "dynamic"},
            })
        self._send_json(200, {"models": models})

    def _handle_api_ps(self):
        running = []
        exp = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        for m in self._get_backend_models():
            if m.get("status", {}).get("value") == "loaded":
                bid = m["id"]
                sz = model_file_size(bid)
                running.append({
                    "name": f"{bid}:latest",
                    "model": f"{bid}:latest",
                    "size": sz,
                    "digest": f"llama-rpc-{bid}",
                    "details": {"format": "gguf", "family": "qwen", "families": ["qwen"]},
                    "expires_at": exp,
                    "size_vram": sz,
                })
        self._send_json(200, {"models": running})

    def _handle_api_show(self):
        body = self._read_body()
        req = json.loads(body.decode("utf-8")) if body else {}
        name = req.get("model") or req.get("name") or "qwen4-35b-tw-ud35-vl-64k:latest"
        bid = resolve_model(name)
        meta = next((c for c in OLLAMA_CATALOG if c[1] == bid), (name, bid, "unknown", "unknown", "qwen"))
        global_ctx, per_ctx = parse_preset_ctx_map()
        ctx_len = per_ctx.get(bid, global_ctx)
        self._send_json(200, {
            "modelfile": f"FROM {bid}.gguf\n",
            "parameters": f"num_ctx {ctx_len}\n",
            "template": "{{ .Prompt }}",
            "details": {
                "parent_model": "",
                "format": "gguf",
                "family": meta[4],
                "families": [meta[4]],
                "parameter_size": meta[2],
                "quantization_level": meta[3],
            },
            "model_info": {
                "general.architecture": meta[4],
                f"{meta[4]}.context_length": ctx_len,
            },
            "capabilities": ["completion", "tools", "thinking"],
        })

    def _handle_api_chat(self):
        body = self._read_body()
        req = json.loads(body.decode("utf-8")) if body else {}
        orig_model = req.get("model", "qwen4-35b-tw-ud35-vl-64k:latest")
        backend_model, sched_dec = schedule_heterogeneous_model(orig_model, req)
        self._req_model = backend_model
        stream = req.get("stream", True)
        messages = req.get("messages", [])

        oai_req = {
            "model": backend_model,
            "messages": messages,
            "stream": bool(stream),
        }
        if req.get("tools"):
            oai_req["tools"] = req["tools"]
        if "think" in req and req["think"] is not None:
            oai_req["chat_template_kwargs"] = {"enable_thinking": bool(req["think"])}
        if req.get("format") == "json":
            oai_req["response_format"] = {"type": "json_object"}
        elif isinstance(req.get("format"), dict):
            oai_req["response_format"] = {"type": "json_schema", "json_schema": {"name": "schema", "schema": req["format"]}}
        map_ollama_options(req.get("options"), oai_req)

        self._stream_or_json_chat(orig_model, oai_req, is_generate=False, pre_acquired=(sched_dec is not None))

    def _handle_api_generate(self):
        body = self._read_body()
        req = json.loads(body.decode("utf-8")) if body else {}
        orig_model = req.get("model", "qwen4-35b-tw-ud35-vl-64k:latest")
        backend_model, sched_dec = schedule_heterogeneous_model(orig_model, req)
        self._req_model = backend_model
        stream = req.get("stream", True)
        messages = []
        if req.get("system"):
            messages.append({"role": "system", "content": req["system"]})
        messages.append({"role": "user", "content": req.get("prompt", "")})

        oai_req = {
            "model": backend_model,
            "messages": messages,
            "stream": bool(stream),
        }
        if req.get("format") == "json":
            oai_req["response_format"] = {"type": "json_object"}
        map_ollama_options(req.get("options"), oai_req)

        self._stream_or_json_chat(orig_model, oai_req, is_generate=True, pre_acquired=(sched_dec is not None))

    def _stream_or_json_chat(self, orig_model, oai_req, is_generate=False, pre_acquired=False):
        t0 = time.monotonic()
        normalize_system_messages("/v1/chat/completions", oai_req)
        stream = oai_req["stream"]
        target_model = oai_req.get("model")
        try:
            ensure_rpc_pool_ready(target_model)
        except Exception:
            if pre_acquired and target_model:
                with SCHED_LOCK:
                    st = SCHED_STATE.get(target_model)
                    if st:
                        st["inflight"] = max(0, st["inflight"] - 1)
            raise
        with _SchedLease(target_model, pre_acquired=pre_acquired) as lease:
            try:
                conn, resp = backend_request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(oai_req).encode("utf-8"),
                    timeout=INFER_BACKEND_TIMEOUT_S,
                )
            except Exception as e:
                lease.ok = False
                return self._send_json(502, {"error": f"Backend error: {e}"})

            if resp.status != 200:
                lease.ok = False
                err_body = resp.read().decode("utf-8", "replace")
                conn.close()
                return self._send_json(resp.status, {"error": err_body})

            if not stream:
                raw = resp.read().decode("utf-8", "replace")
                conn.close()
                d = json.loads(raw)
                choice = (d.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                thinking = msg.get("reasoning_content") or ""
                usage = d.get("usage") or {}
                timings = d.get("timings") or {}
                lease.record_metrics(
                    completion_tokens=usage.get("completion_tokens", 0),
                    predicted_per_second=timings.get("predicted_per_second"),
                )
                total_ns = int((time.monotonic() - t0) * 1e9)
                out = {
                    "model": orig_model,
                    "routed_model": target_model,
                    "created_at": utc_now_iso(),
                    "done": True,
                    "done_reason": choice.get("finish_reason") or "stop",
                    "total_duration": total_ns,
                    "prompt_eval_count": usage.get("prompt_tokens", 0),
                    "prompt_eval_duration": int((timings.get("prompt_ms") or 0) * 1e6),
                    "eval_count": usage.get("completion_tokens", 0),
                    "eval_duration": int((timings.get("predicted_ms") or 0) * 1e6),
                }
                if is_generate:
                    out["response"] = content
                    if thinking:
                        out["thinking"] = thinking
                else:
                    out_msg = {"role": "assistant", "content": content}
                    if thinking:
                        out_msg["thinking"] = thinking
                    if msg.get("tool_calls"):
                        out_msg["tool_calls"] = msg["tool_calls"]
                    out["message"] = out_msg
                return self._send_json(200, out)

            # Streaming NDJSON (Ollama format)
            self.send_response(200)
            self._send_cors_headers()
            if target_model:
                self.send_header("X-ALLM-Routed-Model", str(target_model))
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def write_ndjson(obj):
                line = (json.dumps(obj) + "\n").encode("utf-8")
                self.wfile.write(f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n")
                self.wfile.flush()

            def write_ndjson_heartbeat():
                if is_generate:
                    hb = {"model": orig_model, "created_at": utc_now_iso(), "response": "", "done": False}
                else:
                    hb = {"model": orig_model, "created_at": utc_now_iso(), "message": {"role": "assistant", "content": ""}, "done": False}
                write_ndjson(hb)

            _enable_client_tcp_keepalive(self.connection)

            prompt_tokens = 0
            completion_tokens = 0
            finish_reason = "stop"
            last_client_ts = time.monotonic()

            def _ollama_hb():
                nonlocal last_client_ts
                write_ndjson_heartbeat()
                last_client_ts = time.monotonic()

            try:
                for raw_line in _iter_with_heartbeat(
                    resp.readline, KEEPALIVE_INTERVAL_S, MAX_STREAM_IDLE_S, _ollama_hb
                ):
                    now_m = time.monotonic()
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        if now_m - last_client_ts >= KEEPALIVE_INTERVAL_S:
                            _ollama_hb()
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if ev.get("usage"):
                        prompt_tokens = ev["usage"].get("prompt_tokens", prompt_tokens)
                        completion_tokens = ev["usage"].get("completion_tokens", completion_tokens)
                    if ev.get("timings"):
                        lease.record_metrics(
                            completion_tokens=completion_tokens,
                            predicted_per_second=ev["timings"].get("predicted_per_second"),
                        )
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    content = delta.get("content") or ""
                    thinking = delta.get("reasoning_content") or ""
                    if content or thinking:
                        if is_generate:
                            chunk = {"model": orig_model, "created_at": utc_now_iso(), "response": content, "done": False}
                            if thinking:
                                chunk["thinking"] = thinking
                        else:
                            msg_obj = {"role": "assistant", "content": content}
                            if thinking:
                                msg_obj["thinking"] = thinking
                            chunk = {"model": orig_model, "created_at": utc_now_iso(), "message": msg_obj, "done": False}
                        write_ndjson(chunk)
                        last_client_ts = time.monotonic()

                lease.record_metrics(completion_tokens=completion_tokens)
                total_ns = int((time.monotonic() - t0) * 1e9)
                final = {
                    "model": orig_model,
                    "routed_model": target_model,
                    "created_at": utc_now_iso(),
                    "done": True,
                    "done_reason": finish_reason,
                    "total_duration": total_ns,
                    "prompt_eval_count": prompt_tokens,
                    "eval_count": completion_tokens,
                }
                if is_generate:
                    final["response"] = ""
                else:
                    final["message"] = {"role": "assistant", "content": ""}
                write_ndjson(final)
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                conn.close()

    def _handle_api_embed(self):
        body = self._read_body()
        req = json.loads(body.decode("utf-8")) if body else {}
        orig_model = req.get("model", "qwen4b-tw-dpo-v2-q4_k_m")
        inp = req.get("input", req.get("prompt", ""))
        oai_req = {"model": resolve_model(orig_model), "input": inp}
        ensure_rpc_pool_ready(oai_req["model"])
        conn, resp = backend_request("POST", "/v1/embeddings", body=json.dumps(oai_req).encode("utf-8"), timeout=INFER_BACKEND_TIMEOUT_S)
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        if resp.status != 200:
            return self._send_json(resp.status, {"error": raw})
        d = json.loads(raw)
        embs = [item["embedding"] for item in d.get("data", [])]
        self._send_json(200, {"model": orig_model, "embeddings": embs, "embedding": embs[0] if embs else []})

    def _proxy_passthrough(self, port=None, path=None):
        target_path = path or self.path
        body = self._read_body() if self.command in ("POST", "PUT", "PATCH") else None
        routed_model = None
        sched_pre_acquired = False
        is_infer_post = port is None and urlsplit(target_path).path in INFER_PATHS
        # Rewrite Ollama-style & virtual ('auto'/'fast') model aliases on OpenAI endpoints & free overlapping RPC pools
        if body and (self.path.startswith("/v1/") or self.path.startswith("/models/load")) and "json" in (self.headers.get("Content-Type") or ""):
            try:
                j = json.loads(body.decode("utf-8"))
                if isinstance(j, dict):
                    if "model" in j:
                        if is_infer_post:
                            routed_model, sched_dec = schedule_heterogeneous_model(j["model"], j)
                            sched_pre_acquired = sched_dec is not None
                        else:
                            routed_model = resolve_model(j["model"])
                        j["model"] = routed_model
                        self._req_model = routed_model
                        if port is None:
                            ensure_rpc_pool_ready(j["model"])
                    normalize_system_messages(target_path, j)
                    body = json.dumps(j).encode("utf-8")
            except Exception:
                if sched_pre_acquired and routed_model:
                    with SCHED_LOCK:
                        st = SCHED_STATE.get(routed_model)
                        if st:
                            st["inflight"] = max(0, st["inflight"] - 1)
                    sched_pre_acquired = False

        fwd_headers = {}
        for k, v in self.headers.items():
            lk = k.lower()
            if lk in ("host", "connection", "content-length"):
                continue
            fwd_headers[k] = v
        if body is not None:
            fwd_headers["Content-Length"] = str(len(body))

        req_path_only = urlsplit(target_path).path
        is_responses_api = req_path_only.startswith("/v1/responses")
        req_timeout = INFER_BACKEND_TIMEOUT_S if is_infer_post else 900

        with _SchedLease(routed_model if is_infer_post else None, pre_acquired=sched_pre_acquired) as lease:
            try:
                conn, resp = backend_request(self.command, target_path, body=body, headers=fwd_headers, timeout=req_timeout, port=port)
            except Exception as e:
                lease.ok = False
                return self._send_json(502, {"error": f"Backend unreachable: {e}"})
            if resp.status >= 400:
                lease.ok = False

            self.send_response(resp.status, resp.reason)
            is_chunked = False
            has_cors = False
            is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "").lower()
            for k, v in resp.getheaders():
                lk = k.lower()
                if lk in ("connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "upgrade"):
                    continue
                if lk == "transfer-encoding" and "chunked" in v.lower():
                    is_chunked = True
                if lk == "access-control-allow-origin":
                    has_cors = True
                self.send_header(k, v)
            if routed_model:
                self.send_header("X-ALLM-Routed-Model", str(routed_model))
            if not has_cors:
                self._send_cors_headers()
            self.end_headers()

            def _write_chunk(data: bytes):
                if is_chunked:
                    self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                else:
                    self.wfile.write(data)
                self.wfile.flush()

            # For OpenAI /v1/responses (Codex), SSE comment lines (`: keepalive`) are discarded inside
            # eventsource-stream without waking stream.next(), which triggers `idle timeout waiting for SSE`
            # during multi-minute prefill. Emit a typed `response.in_progress` data event instead, which is
            # explicitly handled as a no-op by codex-rs & OpenAI Responses SDKs while resetting SSE event timers.
            sse_heartbeat = (
                b'event: response.in_progress\ndata: {"type":"response.in_progress"}\n\n'
                if is_responses_api
                else b": keepalive\n\n"
            )
            if is_sse:
                _enable_client_tcp_keepalive(self.connection)

            non_sse_buf = bytearray() if (is_infer_post and not is_sse and resp.status == 200) else None
            last_sse_event_ts = time.monotonic()

            def _sse_hb():
                nonlocal last_sse_event_ts
                _write_chunk(sse_heartbeat)
                last_sse_event_ts = time.monotonic()

            try:
                chunk_iter = (
                    _iter_with_heartbeat(lambda: resp.read1(8192), KEEPALIVE_INTERVAL_S, MAX_STREAM_IDLE_S, _sse_hb)
                    if is_sse
                    else iter(lambda: resp.read1(8192), b"")
                )
                for chunk in chunk_iter:
                    now_m = time.monotonic()
                    if non_sse_buf is not None and len(non_sse_buf) < 262144:
                        non_sse_buf.extend(chunk)
                    elif is_sse:
                        if b"data:" in chunk:
                            last_sse_event_ts = now_m
                        if b"predicted_per_second" in chunk:
                            try:
                                for ln in chunk.decode("utf-8", "ignore").splitlines():
                                    if ln.startswith("data:") and "predicted_per_second" in ln:
                                        ev = json.loads(ln[5:].strip())
                                        tm = ev.get("timings") or {}
                                        us = ev.get("usage") or {}
                                        lease.record_metrics(
                                            completion_tokens=us.get("completion_tokens", 0),
                                            predicted_per_second=tm.get("predicted_per_second"),
                                        )
                            except Exception:
                                pass
                    _write_chunk(chunk)
                    # llama-server sends `:\n\n` every 30s during prefill; upgrade comment-only wakeups
                    # on /v1/responses into a typed `response.in_progress` event so event-level timers reset.
                    if is_sse and is_responses_api and b"data:" not in chunk and (now_m - last_sse_event_ts >= KEEPALIVE_INTERVAL_S):
                        _sse_hb()
                if non_sse_buf:
                    try:
                        jd = json.loads(non_sse_buf.decode("utf-8", "ignore"))
                        tm = jd.get("timings") or {}
                        us = jd.get("usage") or {}
                        lease.record_metrics(
                            completion_tokens=us.get("completion_tokens", 0),
                            predicted_per_second=tm.get("predicted_per_second"),
                        )
                    except Exception:
                        pass
                if is_chunked:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                conn.close()


if __name__ == "__main__":
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), OllamaProxyHandler)
    sys.stderr.write(f"[proxy] Listening on http://{LISTEN_HOST}:{LISTEN_PORT} -> http://{BACKEND_HOST}:{BACKEND_PORT}\n")
    sys.stderr.flush()
    srv.serve_forever()
