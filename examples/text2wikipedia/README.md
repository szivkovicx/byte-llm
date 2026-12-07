# Example: train on several Wikipedia articles (text2wikipedia)

Downloads the plain-text extracts of 10 Wikipedia articles, joins them into one corpus, trains
the byte-level model on it, and samples text from a prompt. It runs on a laptop in a few minutes.

## Quick start

From the repository root:

```bash
pip install -r requirements.txt
bash examples/text2wikipedia/run_example.sh
```

The script runs three steps:

1. `fetch_wikipedia.py` downloads every article in `titles.txt` and writes them into
   `run/corpus.txt`, one after another. Each article starts with its title line. Missing
   articles are skipped and reported. Rate-limit responses (HTTP 429) are retried with backoff.
   It uses the MediaWiki API and only the standard library. Needs internet access.
2. `python -m byte_llm.train` trains on the combined corpus. The last 1% of bytes is validation,
   with at least two windows. Checkpoints go to `run/checkpoints/best.pt` and `last.pt`.
3. `python -m byte_llm.inference` samples text in `next` and `multi` modes.

## Choose the articles

Edit `titles.txt`: one title per line. Blank lines and lines starting with `#` are ignored.
Redirects are followed, and duplicates are removed.

The default list is:

```
Solar System, Bicycle, Honey bee, Mount Everest, Chess,
Printing press, Ocean, Telescope, Bread, Volcano
```

To use another list without editing the default:

```bash
TITLES_FILE=my_titles.txt MAX_STEPS=1000 bash examples/text2wikipedia/run_example.sh
```

You can also call the fetcher directly with repeated `--title` flags:

```bash
python examples/text2wikipedia/fetch_wikipedia.py --title "Bread" --title "Chess" --out corpus.txt
```

| Variable      | Default       | Meaning                                  |
|---------------|---------------|------------------------------------------|
| `TITLES_FILE` | `titles.txt`  | file with one Wikipedia title per line   |
| `LANG_CODE`   | `en`          | Wikipedia language edition               |
| `MAX_STEPS`   | `300`         | training steps                           |
| `PROMPT`      | `The `        | text the samples continue                |
| `PYTHON`      | auto-detected | interpreter (e.g. your `.venv`)          |

## Run the steps by hand

```bash
python examples/text2wikipedia/fetch_wikipedia.py \
  --titles-file examples/text2wikipedia/titles.txt --out run/corpus.txt

python -m byte_llm.train --data run/corpus.txt --out run/checkpoints \
  --d-model 128 --mlp-depth 2 --block-size 256 --dropout 0.3 \
  --lr 1e-3 --warmup-steps 100 --max-steps 300 --eval-interval 50

python -m byte_llm.inference --ckpt run/checkpoints/best.pt --prompt "The " --max-new 300
python -m byte_llm.inference --ckpt run/checkpoints/best.pt --prompt "The " --mode multi
```

## Model size and regularization

The corpus is about 500 KB, but the model is still small and regularized
(`d_model=128`, 2 blocks, dropout 0.3). Larger models memorize text this small. A default-size
model (`d_model=256`, `mlp_depth=4`, 3.2M params) trained on one 17 KB article had validation
loss rising from about 7.4 to 9+ nats, which is worse than uniform guessing (ln 256 ≈ 5.55).

## Measured results

Apple MPS, 300 steps, 0.63M params, the 10-article default list (500,545 bytes).

```
eval step  50: val_loss 3.55   (h0=3.55 h1=3.57 h2=3.54 h3=3.54)
eval step 100: val_loss 3.09   (h0=2.90 h1=3.10 h2=3.16 h3=3.18)
eval step 150: val_loss 2.86   (h0=2.40 h1=2.87 h2=3.06 h3=3.13)
eval step 200: val_loss 2.76   (h0=2.20 h1=2.75 h2=3.00 h3=3.09)
eval step 250: val_loss 2.72   (h0=2.12 h1=2.70 h2=2.97 h3=3.08)
eval step 300: val_loss 2.70   (h0=2.09 h1=2.68 h2=2.96 h3=3.07)  <- best
```

- Validation loss was still falling at step 300, so this run is not converged. A longer run
  (`MAX_STEPS=1000`) is the next thing to measure. It has not been run yet.
- Per-head loss rises with distance. Head 0 (next byte) is about 2.1 nats; head 3 (four bytes
  ahead) is about 3.1.
- The 300-step samples are still mostly nonsense. They have word-like pieces and spacing, but
  do not form sentences yet.
- `multi` mode gives four bytes per forward pass. The output is noisier, because the four bytes
  are sampled independently.

Output lands in `examples/text2wikipedia/run/`, which is gitignored.
