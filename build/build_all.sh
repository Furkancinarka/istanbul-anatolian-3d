#!/bin/bash
# Facades, tiles, landmarks and index, in order. Needs IST_WORK and the downloaded data.
set -e -o pipefail
PY="$IST_WORK/venv/Scripts/python"; LOG="$IST_WORK/work/build.log"; : > "$LOG"
if [ "$1" != "--tiles" ]; then "$PY" facade_fit.py >> "$LOG" 2>&1; NW=4 "$PY" facades.py >> "$LOG" 2>&1; "$PY" facade_lib.py >> "$LOG" 2>&1; "$PY" facade_trim.py >> "$LOG" 2>&1; fi
find ../app/data/f -name '*_*.webp' -delete        # facade pages are regenerated below
"$PY" landmarks.py >> "$LOG" 2>&1; "$PY" monuments.py >> "$LOG" 2>&1; "$PY" tile.py >> "$LOG" 2>&1; "$PY" index.py >> "$LOG" 2>&1; tail -4 "$LOG"
