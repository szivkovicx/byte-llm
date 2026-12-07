#!/usr/bin/env bash
# Example: digit as text -> MNIST-style image of that digit. The model learns raw pixels of 100
# variants (10 per digit); samples are wrapped into PNG files.
#
#   bash examples/text2mnist/run_example.sh
#   MAX_STEPS=8000 PER_DIGIT=10 bash examples/text2mnist/run_example.sh
#
# Env overrides: MAX_STEPS, BODY (mlp|lstm|gru|rnn|transformer), PYTHON (interpreter).
# The interpreter is auto-detected: $PYTHON, active venv, repo .venv, then python3.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [[ -x "$REPO/.venv/bin/python" ]]; then
  PY="$REPO/.venv/bin/python"
else
  PY="python3"
fi
echo "using interpreter: $PY"
MAX_STEPS="${MAX_STEPS:-4000}"
# Variants per digit used for training. 1 = one image per digit (10 examples).
PER_DIGIT="${PER_DIGIT:-1}"
# A PNG is compressed bytes, so the model has to learn the header, chunk layout and deflate
# stream. Attention can look back across the whole file; the MLP body cannot.
BODY="${BODY:-transformer}"
OUT="$HERE/run"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$HERE/mnist/labels.json" ]]; then
  echo "==> 0/4 downloading 10 MNIST images per digit (100 samples)"
  "$PY" "$HERE/fetch_mnist.py" --out "$HERE/mnist"
fi

echo "==> 1/4 building corpus (digit -> 784 raw pixels, $PER_DIGIT variant(s) per digit)"
"$PY" "$HERE/make_corpus.py" --mnist "$HERE/mnist" --out "$OUT" --per-digit "$PER_DIGIT"

echo "==> 2/4 training (body=$BODY, max_steps=$MAX_STEPS)"
"$PY" -m byte_llm.train \
  --data "$OUT/corpus.txt" \
  --out "$OUT/checkpoints" \
  --d-model 128 \
  --body "$BODY" \
  --mlp-depth 2 \
  --n-heads 4 \
  --block-size auto \
  --dropout 0.0 \
  --batch-size 8 \
  --lr 1e-3 \
  --warmup-steps 100 \
  --max-steps "$MAX_STEPS" \
  --eval-interval 500 \
  --num-workers 2

echo "==> 3/4 sampling 5 pixel images per digit, then wrapping them as PNG"
mkdir -p "$OUT/generated"
for d in 0 1 2 3 4 5 6 7 8 9; do
  for s in 0 1 2 3 4; do
    "$PY" -m byte_llm.inference --ckpt "$OUT/checkpoints/best.pt" \
      --input "text:$d" --output file --out-file "$OUT/generated/${d}_$s.raw" \
      --max-bytes 784 --temperature 1.0 --seed "$s" 2>/dev/null
    "$PY" "$HERE/to_png.py" "$OUT/generated/${d}_$s.raw" "$OUT/generated/${d}_$s.png" >/dev/null
  done
done

echo "==> 4/4 comparing generated pixels with the MNIST variants"
"$PY" "$HERE/check_images.py" --mnist "$HERE/mnist" --generated "$OUT/generated"
