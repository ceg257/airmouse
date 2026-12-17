#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p dist packages
stage="$(mktemp -d dist/live.XXXXXX)"
export SALVAGE_OUT="$stage/diagnostic/SpaceSalvage"
"${AIRMOUSE_PYTHON:-python3}" -X utf8 tools/build_salvage_diag.py "$@"
AIRMOUSE_BUNDLE="$stage/model.tar.gz" bash tools/build_double_click_trial_bundle.sh
tar xzf "$stage/model.tar.gz" -C "$stage/diagnostic"
tar czf "$stage/P01-SpaceSalvage-live.tar.gz" -C "$stage" diagnostic
target="${LIVE_PACKAGE:-packages/P01-PinchDirect.tar.gz}"
cp "$stage/P01-SpaceSalvage-live.tar.gz" "$target"
echo "$target"
