import torch

from byte_llm.corpus import (
    Part,
    frame,
    load_corpus,
    parse_frames,
    suggest_block_size,
)
from byte_llm.inference import generate_record, load_model
from byte_llm.model import ModelConfig
from byte_llm.train import TrainConfig, lm_loss, train

IMG = bytes(range(16))

SUPERVISED = """\
### input
Say hello
### output
hello there
### input
![pic](img.bin)
### output
A small picture.
### input
Caption this: [[file:img.bin]]
### output
A sixteen byte file.
### input
[[file:img.bin]]
### output
[[file:img.bin]]
### input
Make a copy of this: [[file:img.bin]]
### output
![cat](img.bin)
"""


def _write(tmp_path, text: str, name="corpus.txt"):
    (tmp_path / "img.bin").write_bytes(IMG)
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_supervised_modes_are_detected(tmp_path):
    corpus = load_corpus(_write(tmp_path, SUPERVISED))
    assert corpus.mode == "supervised"
    labels = [ex.label for ex in corpus.examples]
    assert labels == [
        "text-to-text",
        "file-to-text",
        "text+file-to-text",
        "file-to-file",
        "text+file-to-file",
    ]
    # file links become file parts, text around them stays text
    caption = corpus.examples[2]
    assert [p.kind for p in caption.inputs] == ["text", "file"]
    assert caption.inputs[1].data == IMG
    assert caption.outputs[0].data == b"A sixteen byte file."


def test_plain_corpus_expands_file_links(tmp_path):
    p = _write(tmp_path, "abc [[file:img.bin]] def\nline2")
    corpus = load_corpus(p)
    assert corpus.mode == "lm"
    assert corpus.expanded
    assert corpus.stream == b"abc " + IMG + b" def\nline2"


def test_plain_corpus_without_links_is_unchanged(tmp_path):
    text = "just some text\nwith two lines\n"
    p = tmp_path / "plain.txt"
    p.write_text(text, encoding="utf-8")
    corpus = load_corpus(p)
    assert corpus.mode == "lm" and not corpus.expanded
    assert corpus.stream == text.encode("utf-8")


def test_frame_roundtrip_and_flags():
    parts = [Part("in", "text", b"hi"), Part("in", "file", IMG), Part("out", "text", b"ok")]
    data, flags = frame(parts)
    assert parse_frames(data) == parts
    # only output bytes are flagged as targets
    assert len(flags) == len(data)
    assert sum(flags) == len(frame([parts[2]])[0])


def test_suggested_block_size_fits_every_example(tmp_path):
    corpus = load_corpus(_write(tmp_path, SUPERVISED))
    block = suggest_block_size(corpus, n_predict=2)
    assert block % 16 == 0
    longest = max(len(frame(ex.inputs + ex.outputs)[0]) for ex in corpus.examples)
    assert longest <= block + 2


def test_masked_loss_ignores_masked_positions():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 2, 256)
    targets = torch.randint(0, 256, (2, 4, 2))
    mask = torch.zeros(2, 4, 2)
    loss, _ = lm_loss(logits, targets, mask)
    assert loss.item() == 0.0
    mask[0, 1, 0] = 1
    manual = torch.nn.functional.cross_entropy(
        logits[0, 1, 0:1], targets[0, 1, 0:1]
    )
    loss, per_head = lm_loss(logits, targets, mask)
    assert torch.isclose(loss, manual)
    assert torch.isclose(per_head[0], manual)


def test_train_and_generate_on_supervised_corpus(tmp_path):
    corpus_path = _write(tmp_path, SUPERVISED)
    mcfg = ModelConfig(d_model=32, mlp_depth=1, mlp_mult=2, n_predict=2, block_size=64,
                       conv_dilations=(1, 2), dropout=0.0)
    tcfg = TrainConfig(out_dir=str(tmp_path / "ck"), batch_size=4, max_steps=3,
                       warmup_steps=1, eval_interval=3, log_interval=1, eval_iters=2,
                       num_workers=0, amp=False)
    result = train(str(corpus_path), mcfg, tcfg, verbose=False, save=True)
    assert torch.isfinite(torch.tensor(result["train_loss"]))
    model, cfg = load_model(result["best_path"], torch.device("cpu"))

    payload, declared = generate_record(
        model, [Part("in", "text", b"Say hello")], "text", max_bytes=8, seed=0
    )
    assert len(payload) <= 8 and declared >= 0
    payload, _ = generate_record(
        model, [Part("in", "file", IMG)], "file", max_bytes=4, mode="multi", seed=0
    )
    assert isinstance(payload, bytes) and len(payload) <= 4
