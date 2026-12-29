#!/usr/bin/env python3
"""Minimal zero-dependency MCP stdio server for the Android LLM cluster (allm)."""

import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("ALLM_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
DEFAULT_MODEL = os.environ.get("ALLM_DEFAULT_MODEL", "qwen4-35b-tw-ud35-vl-64k")
SERVER_INFO = {"name": "allm", "version": "1.0.0"}

TOOLS = [
    {
        "name": "allm_chat",
        "description": (
            "Query the local Android LLM cluster (allm) via OpenAI-compatible chat completions. "
            "Use for Traditional Chinese writing/translation, summarization, offline/private text processing, "
            "or getting a second opinion from local models."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "User prompt to send to the local LLM.",
                },
                "system": {
                    "type": "string",
                    "description": "Optional system instruction.",
                },
                "model": {
                    "type": "string",
                    "description": f"Model ID (default: {DEFAULT_MODEL}). Use allm_models to list available models.",
                },
                "temperature": {
                    "type": "number",
                    "description": "Sampling temperature (default: 0.7).",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Maximum tokens to generate (default: 2048).",
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "allm_models",
        "description": "List available models and their current status on the local Android LLM cluster (allm).",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


def http_json(method: str, path: str, payload: dict | None = None, timeout: int = 600) -> dict:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_tool(name: str, args: dict) -> tuple[str, bool]:
    try:
        if name == "allm_models":
            res = http_json("GET", "/models", timeout=15)
            lines = []
            for m in res.get("data", []):
                status = (m.get("status") or {}).get("value", "ready")
                lines.append(f"- {m.get('id')} ({status})")
            return ("\n".join(lines) if lines else "No models reported.", False)

        if name == "allm_chat":
            prompt = args.get("prompt", "")
            if not prompt:
                return ("Error: 'prompt' is required.", True)
            messages = []
            if args.get("system"):
                messages.append({"role": "system", "content": str(args["system"])})
            messages.append({"role": "user", "content": str(prompt)})
            payload = {
                "model": args.get("model") or DEFAULT_MODEL,
                "messages": messages,
                "temperature": args.get("temperature", 0.7),
                "max_tokens": args.get("max_tokens", 2048),
                "stream": False,
            }
            res = http_json("POST", "/chat/completions", payload=payload, timeout=600)
            choices = res.get("choices") or []
            text = (choices[0].get("message") or {}).get("content", "") if choices else ""
            usage = res.get("usage") or {}
            timings = res.get("timings") or {}
            meta_parts = [f"model={res.get('model', payload['model'])}"]
            if usage.get("prompt_tokens") is not None:
                meta_parts.append(f"prompt_tokens={usage['prompt_tokens']}")
            if usage.get("completion_tokens") is not None:
                meta_parts.append(f"completion_tokens={usage['completion_tokens']}")
            if timings.get("predicted_per_second"):
                meta_parts.append(f"speed={timings['predicted_per_second']:.2f} tok/s")
            footer = f"\n\n[{', '.join(meta_parts)}]"
            return (text + footer, False)

        return (f"Unknown tool: {name}", True)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        return (f"HTTP {e.code} from {BASE_URL}: {body}", True)
    except Exception as e:
        return (f"Error calling {BASE_URL}: {e}", True)


def send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if req_id is None:
            continue

        if method == "initialize":
            proto = params.get("protocolVersion") or "2024-11-05"
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            })
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            text, is_err = call_tool(params.get("name", ""), params.get("arguments") or {})
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_err,
                },
            })
        else:
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })


if __name__ == "__main__":
    main()
