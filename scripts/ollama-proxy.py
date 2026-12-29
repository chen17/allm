#!/usr/bin/env python3
"""
Dual-protocol Ollama + OpenAI reverse proxy for llama-server.
Listens on 0.0.0.0:11434 and forwards/translates to llama-server on 127.0.0.1:11435.
"""
import datetime
import http.client
import json
import os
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
}

OLLAMA_CATALOG = [
    ("qwen4-35b-tw-ud35-vl-64k:latest", "qwen4-35b-tw-ud35-vl-64k", "35B", "UD-Q4_K_XL", "qwen4exp"),
    ("gemma-4-26b-a4b-it:latest", "gemma-4-26b-a4b-it", "26B", "QAT-Q4_0", "gemma4"),
    ("gemma-4-e2b-it:latest", "gemma-4-e2b-it", "E2B", "QAT-Q4_0", "gemma4"),
    ("qwen4-35b-tw-dpo-v2:latest", "qwen4-35b-tw-dpo-v2", "35B", "Q4_K_M/Q8_0", "qwen4exp"),
    ("seventeenus/qwen4-35b-tw-dpo-v2:latest", "qwen4-35b-tw-dpo-v2", "35B", "Q4_K_M/Q8_0", "qwen4exp"),
    ("qwen4b-tw-dpo-v2:latest", "qwen4b-tw-dpo-v2-q8_0", "4B", "Q8_0", "qwen35"),
    ("seventeenus/qwen4b-tw-dpo-v2:latest", "qwen4b-tw-dpo-v2-q8_0", "4B", "Q8_0", "qwen35"),
    ("qwen4b-tw-dpo-v2:q4_k_m", "qwen4b-tw-dpo-v2-q4_k_m", "4B", "Q4_K_M", "qwen35"),
    ("seventeenus/qwen4b-tw-dpo-v2:q4_k_m", "qwen4b-tw-dpo-v2-q4_k_m", "4B", "Q4_K_M", "qwen35"),
]


def utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")



def normalize_system_messages(path, j):
    """Merge multiple system/developer messages into the first system/instructions slot
    so strict Jinja templates (e.g. Qwen) do not fail with 'System message must be at the beginning'."""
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


def model_file_size(backend_id):
    p = os.path.join(MODELS_DIR, f"{backend_id}.gguf")
    try:
        return os.path.getsize(os.path.realpath(p))
    except OSError:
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
        orig_model = req.get("model", "qwen4-35b-tw-dpo-v2:latest")
        backend_model = resolve_model(orig_model)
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

        self._stream_or_json_chat(orig_model, oai_req, is_generate=False)

    def _handle_api_generate(self):
        body = self._read_body()
        req = json.loads(body.decode("utf-8")) if body else {}
        orig_model = req.get("model", "qwen4-35b-tw-dpo-v2:latest")
        backend_model = resolve_model(orig_model)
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

        self._stream_or_json_chat(orig_model, oai_req, is_generate=True)

    def _stream_or_json_chat(self, orig_model, oai_req, is_generate=False):
        t0 = time.monotonic()
        stream = oai_req["stream"]
        ensure_rpc_pool_ready(oai_req.get("model"))
        try:
            conn, resp = backend_request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(oai_req).encode("utf-8"),
                timeout=600,
            )
        except Exception as e:
            return self._send_json(502, {"error": f"Backend error: {e}"})

        if resp.status != 200:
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
            total_ns = int((time.monotonic() - t0) * 1e9)
            out = {
                "model": orig_model,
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
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def write_ndjson(obj):
            line = (json.dumps(obj) + "\n").encode("utf-8")
            self.wfile.write(f"{len(line):x}\r\n".encode("ascii") + line + b"\r\n")
            self.wfile.flush()

        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"
        try:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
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

            total_ns = int((time.monotonic() - t0) * 1e9)
            final = {
                "model": orig_model,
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
        except BrokenPipeError:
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
        conn, resp = backend_request("POST", "/v1/embeddings", body=json.dumps(oai_req).encode("utf-8"))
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
        # Rewrite Ollama-style model aliases on OpenAI endpoints & free overlapping RPC pools on model switch
        if body and (self.path.startswith("/v1/") or self.path.startswith("/models/load")) and "json" in (self.headers.get("Content-Type") or ""):
            try:
                j = json.loads(body.decode("utf-8"))
                if isinstance(j, dict):
                    if "model" in j:
                        j["model"] = resolve_model(j["model"])
                        if port is None:
                            ensure_rpc_pool_ready(j["model"])
                    normalize_system_messages(target_path, j)
                    body = json.dumps(j).encode("utf-8")
            except Exception:
                pass

        fwd_headers = {}
        for k, v in self.headers.items():
            lk = k.lower()
            if lk in ("host", "connection", "content-length"):
                continue
            fwd_headers[k] = v
        if body is not None:
            fwd_headers["Content-Length"] = str(len(body))

        try:
            conn, resp = backend_request(self.command, target_path, body=body, headers=fwd_headers, timeout=900, port=port)
        except Exception as e:
            return self._send_json(502, {"error": f"Backend unreachable: {e}"})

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
        if not has_cors:
            self._send_cors_headers()
        self.end_headers()

        def _write_chunk(data: bytes):
            if is_chunked:
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            else:
                self.wfile.write(data)
            self.wfile.flush()

        if is_sse and conn.sock is not None:
            conn.sock.settimeout(15.0)

        try:
            idle_waits = 0
            while True:
                try:
                    chunk = resp.read1(8192)
                    idle_waits = 0
                except TimeoutError:
                    if not is_sse:
                        raise
                    idle_waits += 1
                    if idle_waits > 60:  # 15 min max
                        break
                    _write_chunk(b": keepalive\n\n")
                    continue
                if not chunk:
                    break
                _write_chunk(chunk)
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
