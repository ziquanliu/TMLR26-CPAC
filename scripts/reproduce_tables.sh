#!/usr/bin/env bash
# Run this from the repository root with prepared ImageNet logits.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/reproduce_tables.sh IMAGENET_LOGITS_ROOT" >&2
  exit 2
fi

data_root="$(cd "$1" && pwd)"
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python}"
device="${DEVICE:-cuda}"

for model in vit-large vit-base gpt2; do
  "$python_bin" -m cpac.run --model "$model" --profile paper --check-inputs --data-root "$data_root"
done
for model in vit-large vit-base gpt2; do
  "$python_bin" -m cpac.run --model "$model" --profile paper --data-root "$data_root" --device "$device"
done
"$python_bin" -m cpac.report --profile paper --all-models
