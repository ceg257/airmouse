#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$root/tools/run_double_click_trial.sh" --p01 --interval 0.25 "$@"
