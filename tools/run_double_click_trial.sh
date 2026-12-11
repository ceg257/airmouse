#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$root/infer/f1_double_click_trial.py" ]]; then
    root="$(cd -- "$root/.." && pwd)"
fi
python_bin="${AIRMOUSE_PYTHON:-python3}"
exec "$python_bin" "$root/infer/f1_double_click_trial.py" \
    --pair-model "$root/weights/spectral_svm_f1_shadow.npz" "$@"
