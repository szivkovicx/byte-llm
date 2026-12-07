# Example: digit → MNIST image (text2mnist)

Trains the byte model on pairs of a digit written as text and an image of that digit from
[MNIST](https://huggingface.co/datasets/ylecun/mnist). Given `7`, the model generates a 28×28
grayscale image of a 7.

## Data

`fetch_mnist.py` downloads MNIST test-set images through the Hugging Face datasets-server API.
By default it keeps one image per digit (10 total), which is what the example trains on. Each
image is saved in two forms in `mnist/`:

- `digit_<d>_<k>.png`: the image as a PNG, for viewing.
- `digit_<d>_<k>.raw`: the 784 grayscale pixel bytes (28×28, row by row, 0 = background). This
  is what the model learns.

`labels.json` maps each file to its digit. `--per-label N` downloads more variants per digit.
Pillow is needed for the download and the PNG steps. Install it with `pip install pillow`.

## What it learns

The corpus is supervised (`### input` / `### output`). Each example is a digit and the raw
pixels of one image of it:

```
### input
7
### output
[[file:images/digit_7_0.raw]]
```

The target is the 784 pixel bytes, not a PNG file. A PNG stores the pixels deflate-compressed, so
its length and checksums depend on the content. The model cannot learn those reliably. Raw pixels
have a fixed size and no checksums, so the model only has to learn the image.

## Run it

From the repository root:

```bash
bash examples/text2mnist/run_example.sh
```

The script runs five steps:

0. Downloads the MNIST images into `mnist/` (skipped if `mnist/labels.json` exists).
1. `make_corpus.py` writes `run/corpus.txt` and copies the raw files into `run/images/`.
2. `python -m byte_llm.train` trains a supervised model with the transformer body.
3. `python -m byte_llm.inference` samples 5 images per digit to `run/generated/<d>_<s>.raw`, and
   `to_png.py` wraps each one as a PNG.
4. `check_images.py` compares each generated image with the training variants of its digit. It
   reports the mean pixel error against the closest variant, and writes a PNG next to each raw
   file.

| Variable      | Default       | Meaning                                                    |
|---------------|---------------|------------------------------------------------------------|
| `PER_DIGIT`   | `1`           | training variants per digit (1 = 10 examples)              |
| `MAX_STEPS`   | `4000`        | training steps                                             |
| `BODY`        | `transformer` | sequence body (`mlp`, `lstm`, `gru`, `rnn`, `transformer`) |
| `PYTHON`      | auto-detected | interpreter (e.g. your `.venv`)                            |

To generate one image directly:

```bash
python -m byte_llm.inference --ckpt examples/text2mnist/run/checkpoints/best.pt \
  --input "text:7" --output file --out-file seven.raw \
  --max-bytes 784 --temperature 1.0 --seed 0
python examples/text2mnist/to_png.py seven.raw seven.png
```

Use `--temperature 0` for the most likely image instead of a sample.

## Results (Apple MPS, 4000 steps, transformer, 1 variant per digit)

- Validation loss: 0.0000. With 10 examples the validation rows are the training rows, so this is
  a fit measure, not a held-out score.
- All 50 generated images (5 per digit) match their training image exactly (error 0.0).

With one variant per digit there is nothing to vary, so the samples are identical to the training
images. This shows that the model learned them, not that it can draw new digits.

## Why 1 variant per digit

The example was first run with all 10 variants per digit (100 examples). The model fit the
training set, but generated images were corrupted. Each input digit maps to ten different images,
so the model learns something like the average of those images. Sampling or greedy decoding then
produces a blend of variants, not a clean digit. Keeping one variant per digit avoids this.

To get variety with several variants, the model would need a way to pick one variant at
generation time, not just a digit. That is a larger change and is not in this example.

## Fixed bug: held-out rows

An earlier run had digit 9 wrong. The cause was in `byte_llm/data.py`: the supervised split always
held out at least one row for validation, so with 10 examples the held-out row was digit 9 and the
model never trained on it. The rule now holds rows out only when the corpus has at least 50 rows.
Smaller corpora train on every row, and the log says so.

Output lands in `examples/text2mnist/run/`, which is gitignored.
