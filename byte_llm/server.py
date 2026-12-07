"""OpenAI-compatible HTTP server for ByteMultiTokenLM (standard library only).

Serves the model through the same request/response shape as llama.cpp's server
(`/v1/completions`), so existing OpenAI-style clients can point at it.

Endpoints
  GET  /health
  GET  /v1/models
  POST /v1/completions
       {"prompt": "...", "max_tokens": 128, "temperature": 0.8, "top_k": 40,
        "mode": "next" | "multi", "seed": null}

Tokens are bytes, so `usage` counts bytes, not subword tokens.
Requests run one at a time (the model is shared behind a lock).

    python -m byte_llm.server --ckpt checkpoints/best.pt --host 127.0.0.1 --port 8080
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .inference import generate, load_model
from .model import ByteMultiTokenLM
from .train import pick_device

MAX_NEW_LIMIT = 2048
MAX_BODY_BYTES = 1 << 20  # 1 MiB


class _BadRequest(ValueError):
    pass


def _parse_request(req: dict) -> dict:
    prompt = req.get("prompt", "")
    if not isinstance(prompt, str):
        raise _BadRequest("'prompt' must be a string")
    try:
        max_tokens = int(req.get("max_tokens", 128))
        temperature = float(req.get("temperature", 0.8))
        top_k = req.get("top_k", 40)
        top_k = None if top_k is None else int(top_k)
        seed = req.get("seed")
        seed = None if seed is None else int(seed)
    except (TypeError, ValueError) as e:
        raise _BadRequest(f"invalid numeric parameter: {e}") from e
    mode = req.get("mode", "next")
    if mode not in ("next", "multi"):
        raise _BadRequest("'mode' must be 'next' or 'multi'")
    if not 1 <= max_tokens <= MAX_NEW_LIMIT:
        raise _BadRequest(f"'max_tokens' must be between 1 and {MAX_NEW_LIMIT}")
    if temperature < 0:
        raise _BadRequest("'temperature' must be >= 0")
    return dict(prompt=prompt, max_new=max_tokens, temperature=temperature,
                top_k=top_k, mode=mode, seed=seed)


def make_handler(model: ByteMultiTokenLM, model_name: str, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        server_version = "byte-llm/0.1"

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _error(self, code: int, message: str) -> None:
            self._send(code, {"error": {"message": message, "code": code}})

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [
                    {"id": model_name, "object": "model", "owned_by": "byte-llm"}]})
            else:
                self._error(404, "not found")

        def do_POST(self) -> None:
            if self.path != "/v1/completions":
                return self._error(404, "not found")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._error(400, "invalid Content-Length")
            if length > MAX_BODY_BYTES:
                return self._error(413, "request body too large")
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(payload, dict):
                    raise _BadRequest("request body must be a JSON object")
                params = _parse_request(payload)
            except (json.JSONDecodeError, _BadRequest) as e:
                return self._error(400, str(e))

            with lock:  # one generation at a time on the shared model
                out = generate(model, params["prompt"], params["max_new"],
                               params["temperature"], params["top_k"],
                               params["mode"], params["seed"])
            prompt_bytes = len(params["prompt"].encode("utf-8"))
            self._send(200, {
                "id": "cmpl-" + uuid.uuid4().hex[:12],
                "object": "text_completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": out.decode("utf-8", errors="replace"),
                    "logprobs": None,
                    "finish_reason": "length",
                }],
                "usage": {
                    "prompt_tokens": prompt_bytes,
                    "completion_tokens": len(out),
                    "total_tokens": prompt_bytes + len(out),
                },
            })

        def log_message(self, fmt: str, *args) -> None:
            print(f"{self.address_string()} {fmt % args}", flush=True)

    return Handler


def make_server(model: ByteMultiTokenLM, host: str, port: int,
                model_name: str = "byte-llm") -> ThreadingHTTPServer:
    lock = threading.Lock()
    return ThreadingHTTPServer((host, port), make_handler(model, model_name, lock))


def main() -> None:
    p = argparse.ArgumentParser(description="Serve a byte-llm checkpoint over HTTP")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--model-name", default="byte-llm")
    a = p.parse_args()

    device = pick_device()
    model, cfg = load_model(a.ckpt, device)
    server = make_server(model, a.host, a.port, a.model_name)
    print(f"serving {a.ckpt} on {device} at http://{a.host}:{a.port}/v1/completions "
          f"(N={cfg.n_predict}, body={cfg.body})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
