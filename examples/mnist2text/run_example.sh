#!/usr/bin/env bash
# Example: MNIST image (raw pixels) -> digit as text. Trains on 10 variants per digit (100
# examples) and reports accuracy on the training images and on 10 held-out variants per digit.
#
#   bash examples/mnist2text/run_example.sh
#   MAX_STEPS=8000 bash examples/mnist2text/run_example.sh
#
# Env overrides: MAX_STEPS, BODY (mlp|lstm|gru|rnn|transformer), PER_DIGIT, PYTHON (interpreter).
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
PER_DIGIT="${PER_DIGIT:-10}"
BODY="${BODY:-transformer}"
OUT="$HERE/run"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$HERE/mnist/labels.json" ]]; then
  echo "==> 0/3 downloading 20 MNIST images per digit (10 train, 10 held out)"
  "$PY" "$HERE/fetch_mnist.py" --out "$HERE/mnist" --per-label 20
fi

echo "==> 1/3 building corpus (raw pixels -> digit, $PER_DIGIT variant(s) per digit)"
"$PY" "$HERE/make_corpus.py" --mnist "$HERE/mnist" --out "$OUT" --per-digit "$PER_DIGIT"

echo "==> 2/3 training (body=$BODY, max_steps=$MAX_STEPS)"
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

echo "==> 3/3 classifying training and held-out images"
"$PY" "$HERE/evaluate.py" --ckpt "$OUT/checkpoints/best.pt" --mnist "$HERE/mnist" --per-digit "$PER_DIGIT"
