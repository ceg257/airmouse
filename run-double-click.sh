#!/usr/bin/env bash
# F1 + 双击仲裁试用入口（在仓库根目录执行）。
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
weights="$root/weights/spectral_svm_f1_shadow.npz"
if [[ ! -f "$weights" ]]; then
    echo "missing weights: $weights" >&2
    exit 1
fi
python_bin="${AIRMOUSE_PYTHON:-python3}"
exec "$python_bin" "$root/infer/f1_double_click_trial.py" \
    --pair-model "$weights" "$@"
