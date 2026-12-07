import pytest
import torch

from byte_llm.inference import generate, load_model
from byte_llm.model import ByteEncoder, ByteMultiTokenLM, ModelConfig
from byte_llm.train import lm_loss, make_targets


def small_cfg(**kw) -> ModelConfig:
    base = dict(d_model=32, mlp_depth=2, mlp_mult=2, n_predict=3, block_size=64,
                conv_dilations=(1, 2), dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


def test_encoder_roundtrip_bytes():
    data = bytes(range(256)) + "héllo".encode()
    ids = ByteEncoder.encode(data)
    assert ids.dtype == torch.long and ids.max() <= 255 and ids.min() >= 0
    assert ByteEncoder.decode(ids) == data
    assert ByteEncoder.encode(b"").numel() == 0


def test_output_shape():
    cfg = small_cfg()
    model = ByteMultiTokenLM(cfg)
    logits = model(torch.randint(0, 256, (2, 17)))
    assert logits.shape == (2, 17, cfg.n_predict, 256)


def test_causality():
    """Changing byte t must not change logits at positions < t (no future leakage)."""
    torch.manual_seed(0)
    cfg = small_cfg()
    model = ByteMultiTokenLM(cfg).eval()
    x = torch.randint(0, 256, (1, 40))
    y = x.clone()
    t = 25
    y[0, t] = (y[0, t] + 1) % 256
    with torch.no_grad():
        a, b = model(x), model(y)
    assert torch.allclose(a[:, :t], b[:, :t], atol=1e-6)
    assert not torch.allclose(a[:, t:], b[:, t:])


@pytest.mark.parametrize("body", ["lstm", "gru", "rnn", "transformer"])
def test_recurrent_body_shape_and_causality(body):
    torch.manual_seed(0)
    cfg = small_cfg(body=body, lstm_layers=2)
    model = ByteMultiTokenLM(cfg).eval()
    x = torch.randint(0, 256, (2, 30))
    with torch.no_grad():
        base = model(x)
        assert base.shape == (2, 30, cfg.n_predict, 256)
        y = x.clone()
        y[:, 20] = (y[:, 20] + 1) % 256
        changed = model(y)
    assert torch.allclose(base[:, :20], changed[:, :20], atol=1e-6)


def test_config_roundtrip_keeps_body():
    cfg = small_cfg(body="lstm", lstm_layers=3)
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg
    # checkpoints written before the 'body' option existed default to the MLP body
    old = small_cfg().to_dict()
    del old["body"], old["lstm_layers"]
    assert ModelConfig.from_dict(old).body == "mlp"


def test_targets_and_loss_alignment():
    cfg = small_cfg(n_predict=3, block_size=5)
    window = torch.arange(cfg.block_size + cfg.n_predict, dtype=torch.uint8)[None]
    inputs, targets = make_targets(window, cfg.block_size, cfg.n_predict)
    # head k at position t must target byte t+k+1
    assert torch.equal(targets[0, 0], torch.tensor([1, 2, 3]))
    assert torch.equal(targets[0, -1], torch.tensor([5, 6, 7]))
    loss, per_head = lm_loss(torch.zeros(1, 5, 3, 256), targets)
    assert torch.isclose(loss, torch.log(torch.tensor(256.0)))
    assert per_head.shape == (3,)


def test_generate_both_modes(tmp_path):
    cfg = small_cfg()
    model = ByteMultiTokenLM(cfg)
    ckpt = tmp_path / "c.pt"
    torch.save({"model": model.state_dict(), "model_cfg": cfg.to_dict()}, ckpt)
    loaded, loaded_cfg = load_model(ckpt, torch.device("cpu"))
    assert loaded_cfg == cfg
    for mode in ("next", "multi"):
        out = generate(loaded, "hi", max_new=10, mode=mode, seed=0)
        assert isinstance(out, bytes) and len(out) == 10
    assert generate(loaded, "hi", max_new=7, temperature=0, mode="multi") == \
        generate(loaded, "hi", max_new=7, temperature=0, mode="multi")
