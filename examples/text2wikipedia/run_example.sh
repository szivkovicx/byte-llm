#!/usr/bin/env bash
# End-to-end example: fetch several Wikipedia articles into one corpus, train the byte LM on it,
# sample text.
#
#   bash examples/text2wikipedia/run_example.sh                  # titles from titles.txt
#   TITLES_FILE=my_titles.txt MAX_STEPS=4000 bash examples/text2wikipedia/run_example.sh
#
# Env overrides: TITLES_FILE, LANG_CODE, MAX_STEPS, PYTHON (interpreter), PROMPT.
# The interpreter is auto-detected: active venv, then repo .venv, then python3.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# Interpreter priority: $PYTHON > active virtualenv > repo .venv > python3 on PATH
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
TITLES_FILE="${TITLES_FILE:-$HERE/titles.txt}"
LANG_CODE="${LANG_CODE:-en}"
MAX_STEPS="${MAX_STEPS:-300}"
PROMPT="${PROMPT:-The }"
OUT="$HERE/run"
CORPUS="$OUT/corpus.txt"

mkdir -p "$OUT"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

echo "==> 1/3 fetching pages listed in $TITLES_FILE from $LANG_CODE.wikipedia.org"
"$PY" "$HERE/fetch_wikipedia.py" --titles-file "$TITLES_FILE" --lang "$LANG_CODE" --out "$CORPUS"

echo "==> 2/3 training (max_steps=$MAX_STEPS)"
# The corpus is a few hundred KB or less, so keep the model small and regularized to avoid memorizing it.
# Validation = last 1% of bytes (at least two windows).
"$PY" -m byte_llm.train \
  --data "$CORPUS" \
  --out "$OUT/checkpoints" \
  --d-model 128 \
  --mlp-depth 2 \
  --n-predict 4 \
  --block-size 256 \
  --dropout 0.3 \
  --batch-size 32 \
  --lr 1e-3 \
  --warmup-steps 100 \
  --max-steps "$MAX_STEPS" \
  --eval-interval 50 \
  --num-workers 2

echo "==> 3/3 inference"
echo "--- next-byte mode ---"
"$PY" -m byte_llm.inference --ckpt "$OUT/checkpoints/best.pt" \
  --prompt "$PROMPT" --max-new 300 --temperature 0.8 --top-k 40 --seed 0
echo
echo "--- multi-byte mode (4 bytes per forward pass) ---"
"$PY" -m byte_llm.inference --ckpt "$OUT/checkpoints/best.pt" \
  --prompt "$PROMPT" --max-new 300 --temperature 0.8 --top-k 40 --mode multi --seed 0
