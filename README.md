![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=pytorch&logoColor=white)

# ByteLLM

![ByteLLM architecture diagram](assets/architecture_diagram.png)

A small experimental language model in PyTorch that works directly on bytes and predicts
several bytes per forward pass. It is a research sketch rather than a finished product.

```
Input ─► ByteEncoder ─► Embedding(256, d) ─► CausalConv (dilated, residual)
      ─► body: MLP | LSTM | GRU | RNN | Transformer
      ─► N linear heads, each a softmax over 256 byte values
```

- **Vocabulary:** the 256 byte values. No tokenizer, no merges, no unknown token.
- **Multi-byte prediction:** head `k` at position `t` predicts the byte at `t+k+1`. Training
  uses all N heads. Inference can use one head (`next`) or all of them (`multi`).
- **Causality:** every body is causal. Future bytes never change earlier predictions. This is
  tested for each body.
- **Any input, any output:** everything is bytes, so the model has no notion of a file type.
  Text, images, audio, or binary data can be an input or an output (see *Corpus formats*).
  The practical limits are the context window and how learnable the format is.
- **Architecture search:** `--ga` runs an NSGA-II search over model and optimizer settings. It
  minimizes train loss, validation loss, parameter count, and validation trend together and returns the Pareto
  front. It uses the same trainer, so it works with every corpus format (see *Architecture search*).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # torch>=2.2, numpy>=1.24 (pytest>=7 for tests)
pytest -q tests
```

## Model bodies

The body is the sequence model that runs after the causal convolution. Choose it with `--body`.

| Body | Mixes positions with | Notes |
|---|---|---|
| `mlp` (default) | none (per-position residual MLP blocks; context comes from the conv) | fastest; receptive field set by the conv dilations |
| `lstm` | LSTM cells | sequential in time; `--lstm-layers` stacked layers |
| `gru` | GRU cells | sequential in time; `--lstm-layers` stacked layers |
| `rnn` | tanh RNN cells | sequential in time; simplest recurrent option |
| `transformer` | causal multi-head self-attention | parallel over positions; learned position embedding |

Every recurrent body is wrapped as `LayerNorm(x + RNN(x))`. The transformer uses pre-norm blocks:
causal attention, then a GELU feed-forward layer, both with residual connections.

Settings by body:

- `mlp` uses `--mlp-depth` (residual blocks) and `--mlp-mult` (expansion width).
- `transformer` uses `--mlp-depth` (number of blocks), `--mlp-mult` (feed-forward width), and
  `--n-heads` (attention heads). `--d-model` must divide evenly by `--n-heads`.
- `lstm`, `gru`, and `rnn` use `--lstm-layers` (stacked layers). The flag name is historical; it
  applies to any recurrent body.
- Attention cost grows with the square of `--block-size`, so 256–512 bytes is a practical range.
- The transformer's learned position embedding has `block_size` entries. A longer input raises an
  error during training. During inference only the last `block_size` bytes are used.

## Training

```bash
python -m byte_llm.train --data corpus.txt --out checkpoints
```

A transformer example:

```bash
python -m byte_llm.train --data corpus.txt --out ck --body transformer \
  --mlp-depth 2 --d-model 128 --n-heads 4 --block-size 256
```

Devices are picked automatically: CUDA, then Apple MPS, then CPU. Multi-GPU runs use `torchrun`:

```bash
torchrun --standalone --nproc_per_node=8 -m byte_llm.train --data corpus.txt
```

Checkpoints go to `<out>/best.pt` (lowest validation loss) and `<out>/last.pt`. Resume with
`--resume <file>`.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--data` | required | corpus file (plain or supervised, see *Corpus formats*) |
| `--out` | `checkpoints` | output directory |
| `--body {mlp,lstm,gru,rnn,transformer}` | `mlp` | sequence body after the convolution |
| `--d-model` | 256 | hidden width |
| `--mlp-depth` | 4 | residual MLP blocks (`mlp`) or transformer blocks (`transformer`) |
| `--mlp-mult` | 4 | expansion width (`mlp`) or feed-forward width (`transformer`) |
| `--lstm-layers` | 2 | stacked layers for `lstm`, `gru`, `rnn` |
| `--n-heads` | 4 | attention heads (`transformer`) |
| `--n-predict` | 4 | N output heads, bytes predicted per step |
| `--block-size` | 512 | context length in bytes, or `auto` (see *Corpus formats*) |
| `--dropout` | 0.1 | dropout rate |
| `--batch-size` | 64 | per-device batch size |
| `--grad-accum` | 1 | gradient accumulation steps |
| `--lr` | 3e-4 | peak learning rate (AdamW, cosine schedule) |
| `--weight-decay` | 0.1 | AdamW weight decay |
| `--warmup-steps` | 200 | linear warmup before the cosine schedule |
| `--max-steps` | 5000 | total optimizer steps |
| `--eval-interval` | 250 | steps between validation runs |
| `--num-workers` | 4 | data-loading worker processes |
| `--no-amp` | off | disable mixed precision |
| `--compile` | off | `torch.compile` the model |
| `--resume` | none | checkpoint to resume from |
| `--seed` | 1337 | random seed |
| `--ga` | off | run the architecture search instead of training (see below) |
| `--ga-population` | 12 | candidates per generation |
| `--ga-generations` | 5 | generations |
| `--ga-eval-steps` | 200 | training steps per candidate |
| `--ga-mutation-rate` | 0.2 | per-gene mutation probability |
| `--ga-seed` | 0 | search seed |

For a plain corpus, the last 1% of the bytes is held out for validation (at least two windows).
For a supervised corpus, 1% of the rows is held out when there are at least 50 rows; smaller
corpora train on every row and validate on the same rows (a fit measure, not held-out). Training logs the loss,
throughput in bytes/s (training positions processed per second, not inference speed), and
per-head validation loss. Optimization uses cosine LR with warmup, gradient clipping, AdamW, and
the data loader described under *Performance notes*.

## Corpus formats

The format is detected from the file.

**Plain corpus** (no markers). The whole file is one byte stream, and every byte is a target.
File links are replaced in place by the linked file's bytes.

**Supervised corpus** (`### input` / `### output` sections). Each input section followed by an
output section is one example. A section can mix text and file links:

```
### input
Caption this: [[file:images/cat.png]]
### output
a tiny picture
### input
[[file:images/cat.png]]
### output
[[file:images/cat.png]]
```

File links are `[[file:PATH]]` or a local markdown image `![alt](PATH)`. Paths are relative to
the corpus directory. Remote links are ignored.

Examples fall into five kinds: `text-to-text`, `file-to-text`, `text+file-to-text`,
`file-to-file`, and `text+file-to-file`. Training logs how many of each it found.

Each part is framed as `header byte | 4-byte big-endian length | payload`, with header values
`0x01` (input text), `0x02` (input file), `0x03` (output text), and `0x04` (output file). Only
output bytes are training targets. An example must fit in `block_size + n_predict` bytes. Longer
examples are skipped and reported. `--block-size auto` sets the block size to fit the longest one.

Files compete for the context window, so keep them small. Compressed formats such as PNG are
harder to learn than raw bytes. Small datasets are prone to memorization.

## Architecture search

`--ga` runs NSGA-II over the genome below and returns the Pareto front. All four objectives are
minimized:

1. **train_loss:** mean of the last three logged training losses of the candidate's short run.
2. **val_loss:** best validation loss reached during that run.
3. **params:** parameter count, computed from the config without training.
4. **val_trend:** least-squares slope of the validation loss across the run's evaluations, per
   evaluation. A negative slope means the loss was still falling at the end. A positive slope
   means it rose, which is a sign of overfitting. Lower is better, so the search favors curves
   that keep improving. With only a few evaluations per candidate, the slope is a rough signal.

```bash
python -m byte_llm.train --data corpus.txt --out checkpoints --ga \
  --ga-population 12 --ga-generations 5 --ga-eval-steps 200 --ga-seed 0
```

The genome (defined as `SPACE` in `byte_llm/genetic.py`):

| Gene | Values |
|---|---|
| `d_model` | 64, 128, 192, 256 |
| `body` | mlp, lstm, gru, rnn, transformer (each candidate picks one) |
| `mlp_depth` | 1, 2, 3, 4, 6 (used by mlp and transformer; ignored by recurrent bodies) |
| `mlp_mult` | 2, 4 (used by mlp and transformer; ignored by recurrent bodies) |
| `lstm_layers` | 1, 2, 3 (used by lstm, gru, rnn; ignored by mlp and transformer) |
| `dropout` | 0.0, 0.1, 0.2, 0.3 |
| `block_size` | 128, 256, 512 |
| `lr` | 1e-4, 3e-4, 1e-3, 3e-3 |
| `weight_decay` | 0.0, 0.01, 0.1 |

Genes that a body does not use are ignored when checking for duplicates, so equivalent
configurations are not trained twice.

`--n-heads` is not searched. Every candidate uses the value from the base config (default 4), so
the transformer's head count is fixed during the search. Every `d_model` value in the space is
divisible by 4, so the default is always valid. If you change `--n-heads`, pick a value that divides
all of `64, 128, 192, 256` (1, 2, 4, or 8).

Selection works as follows: non-dominated sorting ranks the candidates, crowding distance keeps
the front spread out, parents are chosen by binary tournament, children come from uniform
crossover and per-gene mutation, and the next generation keeps the best survivors of parents and
children. A failed run (for example an out-of-memory error) gets a penalty value of 1e9 on every
objective.

- Smaller models are not preferred automatically. The front keeps every trade-off, so pick the
  point that fits your budget.
- Results go to `<out>/ga/history.jsonl` (every evaluation, including errors) and
  `<out>/ga/pareto.json` (the front). A table and a ready-to-run training command for the first
  front member are printed.
- The cost is about `population × generations` short runs, on one process only (do not use
  `torchrun` with `--ga`). Short runs favor fast learners, so raise `--ga-eval-steps` for a fairer
  ranking.

## Inference

```bash
# one byte per forward pass
python -m byte_llm.inference --ckpt checkpoints/best.pt --prompt "Once upon" --max-new 300

# N bytes per forward pass: faster, noisier
python -m byte_llm.inference --ckpt checkpoints/best.pt --prompt "Once upon" --mode multi

# timing and throughput on stderr
python -m byte_llm.inference --ckpt checkpoints/best.pt --prompt "Once upon" --info
```

| Flag | Default | Meaning |
|---|---|---|
| `--ckpt` | required | checkpoint (`best.pt` or `last.pt`) |
| `--prompt` | empty | text prompt |
| `--max-new` | 200 | bytes to generate |
| `--temperature` | 0.8 | sampling temperature (0 is greedy) |
| `--top-k` | 40 | top-k filter |
| `--mode {next,multi}` | `next` | one head per pass, or all N heads per pass |
| `--seed` | none | sampling seed |
| `--info` | off | timing and throughput on stderr |

`--info` reports the device, model size, load time, generation time, bytes/s, milliseconds per
forward pass, and bytes per forward pass. Each `multi` pass yields N bytes at about the cost of one
`next` pass, so throughput is higher, but the N bytes are sampled independently.

If the prompt is longer than `block_size`, only its last `block_size` bytes are used and a warning
is printed.

**Supervised (record) mode.** Pass one or more `--input` parts, in order, and choose an output
kind:

```bash
python -m byte_llm.inference --ckpt ck/best.pt --input "text:Say hello" --output text

python -m byte_llm.inference --ckpt ck/best.pt --input "text:Caption this:" \
  --input "file:images/cat.png" --output file --out-file out.png
```

| Flag | Default | Meaning |
|---|---|---|
| `--input` | none | input part in order, `text:...` or `file:PATH` (repeatable) |
| `--output {text,file}` | `text` | output kind |
| `--out-file` | none | where to write a file output |
| `--max-bytes` | 4096 | maximum payload bytes to sample |

The output header is forced, and the model writes the 4-byte length greedily. The CLI prints the
declared length, then samples at most `--max-bytes` payload bytes. A warning is printed when the
input is longer than the context window.

From Python:

```python
from byte_llm.inference import load_model, generate
model, cfg = load_model("checkpoints/best.pt")
print(generate(model, "Hello", max_new=100, temperature=0.8, top_k=40).decode(errors="replace"))
```

## HTTP server

```bash
python -m byte_llm.server --ckpt checkpoints/best.pt --host 127.0.0.1 --port 8080

curl localhost:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "The ", "max_tokens": 80, "temperature": 0.8, "top_k": 40, "mode": "next"}'
```

| Flag | Default | Meaning |
|---|---|---|
| `--ckpt` | required | checkpoint to serve |
| `--host` | `127.0.0.1` | bind address |
| `--port` | 8080 | port |
| `--model-name` | `byte-llm` | name reported by `/v1/models` |

Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/completions`. The completion request takes
`prompt`, `max_tokens`, `temperature`, `top_k`, `mode`, and `seed`. Responses use the OpenAI
completion shape, and `usage` counts bytes. Requests run one at a time. The server handles plain
prompts only; supervised (record) inputs are not supported yet.

**Not loadable by llama.cpp.** Stock llama.cpp only runs its built-in architectures, and this
one is custom. Running it there would require adding the architecture to llama.cpp and writing a
GGUF converter.

## Example: several Wikipedia pages

`examples/text2wikipedia/` downloads the articles listed in `titles.txt`, joins them into one
corpus, trains a small model on it, and samples text.

```bash
bash examples/text2wikipedia/run_example.sh
```

Environment overrides: `TITLES_FILE` (default `titles.txt`, one title per line), `LANG_CODE` (`en`),
`MAX_STEPS` (`300`), `PROMPT`, and `PYTHON` (interpreter). The script picks its interpreter in this order: `$PYTHON`,
the active virtualenv, the repo's `.venv`, then `python3`. Output goes to
`examples/text2wikipedia/run/`, which is git-ignored.

The default `titles.txt` has 10 articles, about 500 KB combined. The example uses a small,
regularized model (`d_model` 128, 2 blocks, dropout 0.3) because larger models memorize text
this small. In a 300-step run on this corpus, validation loss was still falling (2.70 at step 300).
See that folder's README for step-by-step commands and the earlier single-article measurements.

## Performance notes

- The corpus is read through `np.memmap`, and windows are drawn in parallel `DataLoader` workers
  (persistent workers, prefetch, pinned memory). Supervised rows are held in memory.
- Bytes move as `uint8` and are cast to `int64` on the accelerator, which cuts host-to-device
  traffic.
- CUDA runs use bf16 autocast, TF32 matmuls, cuDNN autotuning, and fused AdamW.
- With DDP and gradient accumulation, `no_sync()` skips the all-reduce on intermediate
  micro-batches.
- The N heads are one fused `Linear(d, N*256)`, which is equivalent to N separate linear layers.
- The device is synchronized only at log intervals.
- `--compile` applies `torch.compile` to the forward pass. It has not been tested on CUDA here.

## Tests

```bash
pytest -q tests
```

26 tests in four files:

- `test_model.py`: encoder round-trip, output shapes, causality for LSTM, GRU, RNN, and
  transformer, config round-trip (keeps the body), target alignment, and both generation modes.
- `test_corpus.py`: the five example kinds, plain and supervised detection, file-link expansion,
  framing round-trip, block-size suggestion, the masked loss, and a short supervised training run
  followed by generation.
- `test_genetic.py`: dominance over four objectives, the validation-trend slope, parameter counting, non-dominated sorting,
  crowding distance, genome deduplication, and mutation staying within the space.
- `test_server.py`: endpoints, completion, and rejection of bad requests.

Only the Apple MPS and CPU paths were run here. CUDA and multi-GPU DDP were not tested.

## Layout

```
byte_llm/
  model.py      ByteEncoder, CausalConv, ResidualMLP, LSTMBody, RecurrentBody (GRU/RNN),
                CausalSelfAttention, TransformerBody, ByteMultiTokenLM, ModelConfig
  data.py       datasets: memmap windows for plain corpora, masked rows for supervised ones
  corpus.py     corpus parsing, file links, framing, block-size suggestion
  train.py      train(), LR schedule, masked loss, evaluation, checkpoints, DDP, CLI
  genetic.py    NSGA-II search over architecture and optimizer genes (SPACE)
  inference.py  load_model(), generate(), generate_record(), CLI
  server.py     OpenAI-style HTTP completion server (standard library)
examples/text2wikipedia/       fetch several articles into one corpus, train, and sample
examples/text2mnist/          digit (text) → MNIST image of that digit (raw pixels), supervised
examples/mnist2text/          MNIST image (raw pixels) → digit as text, supervised
tests/          test_model, test_corpus, test_genetic, test_server
```
