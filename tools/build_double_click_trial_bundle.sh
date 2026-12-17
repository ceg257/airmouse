#!/usr/bin/env bash
# 打包双击试用 bundle（在仓库根目录执行；产物在 dist/）。
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
stamp="$(date +%Y%m%d-%H%M)"
out="${AIRMOUSE_BUNDLE:-$root/dist/airmouse-double-click-trial-$stamp.tar.gz}"
mkdir -p "$root/dist"

for f in \
    docs/experiment_1214.md tools/evaluate_trial.py tools/trial_template.csv collect/01_单双击补采.md collect/02_多用户采集.md collect/session_qc.py collect/capture_protocol.py \
    run-scroll.sh run-drag.sh run-combined.sh infer/pinch_drag.py infer/status_hud.py infer/decoder_trace.py docs/pinch_trial.md \
    infer/live_session.py tools/live_report.py run-diagnostic.sh docs/live.md run-p01.sh run-p01-720.sh run-p01-recall.sh infer/quiet_baseline.py infer/p01_tcn.py weights/tcn_solo_{23,43,73}.pt docs/p01.md \
    run-double-click.sh \
    tools/run_double_click_trial.sh \
    docs/double_click_trial.md \
    weights/spectral_svm_f1_shadow.npz \
    infer/double_click_trial.py \
    infer/f1_double_click_trial.py \
    infer/double_click_features.py \
    infer/left_click_arbiter.py \
    infer/rk_protocol.py \
    infer/requirements-double-click.txt \
    releases/20261208-tcn-shadow/README.md \
    releases/20261208-tcn-shadow/replay.py \
    releases/20261208-tcn-shadow/f1_live_click_cursor.py \
    releases/20261208-tcn-shadow/config.json \
    releases/20261208-tcn-shadow/release.json \
    releases/20261208-tcn-shadow/manifest.json \
    releases/20261208-tcn-shadow/requirements.txt; do
    if [[ ! -e "$root/$f" ]]; then
        echo "missing: $f" >&2
        exit 1
    fi
done

tar --exclude='__pycache__' --exclude='*.pyc' -czf "$out" -C "$root" \
    docs/experiment_1214.md tools/evaluate_trial.py tools/trial_template.csv collect/01_单双击补采.md collect/02_多用户采集.md collect/session_qc.py collect/capture_protocol.py \
    run-scroll.sh run-drag.sh run-combined.sh infer/pinch_drag.py infer/status_hud.py infer/decoder_trace.py docs/pinch_trial.md \
    infer/live_session.py tools/live_report.py run-diagnostic.sh docs/live.md run-p01.sh run-p01-720.sh run-p01-recall.sh infer/quiet_baseline.py infer/p01_tcn.py weights/tcn_solo_{23,43,73}.pt docs/p01.md \
    run-double-click.sh \
    tools/run_double_click_trial.sh \
    docs/double_click_trial.md \
    weights/spectral_svm_f1_shadow.npz \
    infer/double_click_trial.py \
    infer/f1_double_click_trial.py \
    infer/double_click_features.py \
    infer/left_click_arbiter.py \
    infer/rk_protocol.py \
    infer/requirements-double-click.txt \
    releases/20261208-tcn-shadow

echo "bundle: $out"
ls -lh "$out"
