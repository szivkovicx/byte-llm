import json
import threading
import urllib.error
import urllib.request

import torch

from byte_llm.model import ByteMultiTokenLM, ModelConfig
from byte_llm.server import make_server


def _start():
    cfg = ModelConfig(d_model=32, mlp_depth=1, mlp_mult=2, n_predict=3, block_size=32,
                      conv_dilations=(1, 2), dropout=0.0)
    torch.manual_seed(0)
    model = ByteMultiTokenLM(cfg).eval()
    server = make_server(model, "127.0.0.1", 0, model_name="test-model")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_endpoints_and_completion():
    server, base = _start()
    try:
        with urllib.request.urlopen(base + "/health") as r:
            assert json.loads(r.read()) == {"status": "ok"}
        with urllib.request.urlopen(base + "/v1/models") as r:
            assert json.loads(r.read())["data"][0]["id"] == "test-model"

        code, body = _post(base + "/v1/completions",
                           {"prompt": "hi", "max_tokens": 12, "seed": 0, "mode": "multi"})
        assert code == 200
        assert body["object"] == "text_completion"
        assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 12, "total_tokens": 14}
        assert body["choices"][0]["finish_reason"] == "length"
    finally:
        server.shutdown()
        server.server_close()


def test_bad_requests_are_rejected():
    server, base = _start()
    try:
        assert _post(base + "/v1/completions", {"prompt": 5})[0] == 400
        assert _post(base + "/v1/completions", {"prompt": "x", "mode": "bogus"})[0] == 400
        assert _post(base + "/v1/completions", {"prompt": "x", "max_tokens": 0})[0] == 400
        assert _post(base + "/v1/completions", {"prompt": "x", "temperature": "hot"})[0] == 400
        assert _post(base + "/nope", {})[0] == 404
    finally:
        server.shutdown()
        server.server_close()
