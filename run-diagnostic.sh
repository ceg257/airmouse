#!/usr/bin/env bash
set -euo pipefail
umask 077
export DISPLAY="${SALVAGE_DISPLAY:-:0}"
cd -- "$(dirname -- "$0")"
base="${HOME}/airmouse-recordings"
mkdir -p "$base"
case "${1:-}" in
    game|report|export)
        if [[ "${1:-}" != game && -n "${2:-}" ]]; then
            dir="$2"
        else
            test -s "$base/current.txt" || { echo 'Start the diagnostic model first'; exit 1; }
            dir="$(cat "$base/current.txt")"
        fi ;;
esac
if [[ "${1:-}" == game ]]; then
    test -f SpaceSalvage/bridge.py || { echo 'Extract packages/P01-SpaceSalvage-live.tar.gz and run inside diagnostic/'; exit 1; }
    test -f "$dir/session.jsonl" || { echo 'Start the model first'; exit 1; }
    exec "${AIRMOUSE_PYTHON:-python3}" -B SpaceSalvage/bridge.py --open --log "$dir/session.jsonl" --record "$dir/game.jsonl"
fi
if [[ "${1:-}" == report ]]; then
    exec "${AIRMOUSE_PYTHON:-python3}" tools/live_report.py "$dir"
fi
if [[ "${1:-}" == export ]]; then
    "${AIRMOUSE_PYTHON:-python3}" tools/live_report.py "$dir" --export
    archive="$base/$(basename "$dir").tar.gz"
    tar -czf "$archive" -C "$(dirname "$dir")" -- "$(basename "$dir")"
    echo "Private recording: $archive"
    exit 0
fi
case "${1:-recall}" in
    recall) script=run-p01-recall.sh ;;
    fixed) script=run-p01-720.sh ;;
    dynamic) script=run-p01.sh ;;
    *) echo "Use recall, fixed, dynamic, game, report, or export"; exit 2 ;;
esac
exec bash "$script" --record-live "$base" --pinch-mode combined --click
