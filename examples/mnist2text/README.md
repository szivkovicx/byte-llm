# Example: MNIST image → digit as text (mnist2text)

The reverse of `text2mnist`. The model reads the raw pixels of a handwritten digit image and
writes the digit as text. Given an image of a 7, it outputs `7`.

## Data

`fetch_mnist.py` downloads MNIST test-set images through the Hugging Face datasets-server API.
It fetches 20 images per digit (200 total). Each image is saved as:

- `digit_<d>_<k>.png`: the image as a PNG, for viewing.
- `digit_<d>_<k>.raw`: the 784 grayscale pixel bytes (28×28, row by row, 0 = background). The
  model reads these.

`labels.json` maps each file to its digit. Variants `k` = 0–9 are used for training. Variants
10–19 are held out and used only by `evaluate.py`. Pillow is needed for the download. Install it
with `pip install pillow`.

## What it learns

The corpus is supervised (`### input` / `### output`). Each example is one image and its digit:

```
### input
[[file:images/digit_7_0.raw]]
### output
7
```

Only the output byte is a training target. The model sees the 784 pixel bytes and learns to write
the digit after them. The output is short, so the model's input is the main part of each example.

## Run it

From the repository root:

```bash
bash examples/mnist2text/run_example.sh
```

The script runs four steps:

0. Downloads 20 MNIST images per digit into `mnist/` (skipped if `mnist/labels.json` exists).
1. `make_corpus.py` writes `run/corpus.txt` with 10 variants per digit (100 examples).
2. `python -m byte_llm.train` trains a supervised model with the transformer body.
3. `evaluate.py` classifies every training image and every held-out image, and reports accuracy
   per digit and the list of misclassified files.

| Variable    | Default       | Meaning                                                    |
|-------------|---------------|------------------------------------------------------------|
| `PER_DIGIT` | `10`          | training variants per digit (10 = 100 examples)            |
| `MAX_STEPS` | `4000`        | training steps                                             |
| `BODY`      | `transformer` | sequence body (`mlp`, `lstm`, `gru`, `rnn`, `transformer`) |
| `PYTHON`    | auto-detected | interpreter (e.g. your `.venv`)                            |

To classify one image directly:

```bash
python -m byte_llm.inference --ckpt examples/mnist2text/run/checkpoints/best.pt \
  --input "file:examples/mnist2text/mnist/digit_7_0.raw" --output text \
  --max-bytes 8 --temperature 0
```

The CLI prints the digit followed by a newline (`7`). Use `digit_<d>_<k>.raw` files 10–19 for
images the model has not seen.

## Results

Results are in the section below. They come from one run on Apple MPS. Accuracy on the
training images measures fit. Accuracy on the held-out images measures whether the model
classifies digits it has not seen.

Apple MPS, transformer, 4000 steps, 0.86M params, 10 training variants per digit.

| Split                         | Correct | Accuracy |
|-------------------------------|---------|----------|
| Training images (10 per digit) | 99 / 100 | 99.0%    |
| Held-out images (10 per digit) | 33 / 100 | 33.0%    |

- Per digit, training accuracy is 10/10 for every digit except 9 (9/10). Held-out accuracy
  ranges from 1/10 (digits 2 and 3) to 10/10 (digit 1).
- The checkpoint used is step 500, the one with the lowest validation loss. That validation set
  is a single example, so the choice is weak. Accuracy was measured only for this checkpoint;
  the step-4000 checkpoint was not evaluated.
- The model memorizes its training images. It does not yet classify new images of the same digits.
  More variants per digit, or a body with a stronger image prior, would be the next things to test.
  Neither has been run.

## Notes

- The validation loss printed during training is computed on the last 1% of the 100 rows, which is
  one example. It is not a useful measure of accuracy. Use `evaluate.py`.
- Output lands in `examples/mnist2text/run/`, which is gitignored.
