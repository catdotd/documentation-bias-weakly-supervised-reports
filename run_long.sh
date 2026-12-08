#!/bin/bash
# run_long.sh: runs one long stage in a loop that survives crashes and memory stops (item 12).
#
# Usage, from the project's code folder (keep the lid open and the Mac plugged in):
#   caffeinate -dimsu bash run_long.sh pilot        8      (pilot, stop cleanly after about 8 hours)
#   caffeinate -dimsu bash run_long.sh grid-seed0   8
#   caffeinate -dimsu bash run_long.sh grid-rest    8
# The number of hours is optional; without it the stage runs until it is finished. Extra options (for example
# --device cuda) can follow the hours and are passed on to run_grid_cli.py.
#
# What it does:
#   - finished, or time limit reached (exit 0): stops.
#   - refused to start (exit 5), wrong command (exit 2), Control+C (exit 130): stops and says why.
#   - any other exit (memory stop, crash): restarts after 20 seconds and resumes where it stopped, unless three attempts in a
#     row made no progress, which means something needs a person.
# Every line, including errors, goes to outputs/long_run_<stage>.log (run_grid_cli.py writes there too).
stage="$1"; shift; hours=""
if [[ "$1" =~ ^[0-9]+([.][0-9]+)?$ ]]; then hours="$1"; shift; fi
case "$stage" in pilot|grid-seed0|grid-rest) ;; *) echo "Usage: caffeinate -dimsu bash run_long.sh pilot|grid-seed0|grid-rest [hours]"; exit 2;; esac
out="${OUT_DIR:-outputs}"; mkdir -p "$out"; logf="$out/long_run_$stage.log"
export HF_HUB_OFFLINE=1
say() { echo "[run_long $(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$logf"; }
until_arg=()
if [ -n "$hours" ]; then until_ts=$(python3 -c "import time; print(time.time() + float('$hours') * 3600)"); until_arg=(--until "$until_ts"); fi
progress() { ls "$out"/runs/*.json "$out"/pilot/*__seed*.json 2>/dev/null | wc -l | tr -d ' '; }
prev=$(progress); same=0
for attempt in $(seq 1 100); do
  say "attempt $attempt: python3 run_grid_cli.py $stage ${until_arg[*]} $*"
  python3 run_grid_cli.py "$stage" "${until_arg[@]}" "$@"; code=$?
  case $code in
    0)   say "STOPPED: $stage finished or reached its time limit. See $logf."; exit 0;;
    2)   say "STOPPED: wrong command (exit 2)."; exit 2;;
    5)   say "STOPPED: refused to start (exit 5). The reason is in the lines above and in $logf."; exit 5;;
    130) say "STOPPED by Control+C. The same command resumes."; exit 130;;
  esac
  now=$(progress)
  if [ "$now" = "$prev" ]; then same=$((same + 1)); else same=0; fi
  prev="$now"
  if [ $same -ge 3 ]; then say "NO PROGRESS in 3 attempts in a row (exit code $code). Something needs a person: send $logf."; exit 4; fi
  if [ -n "$hours" ] && python3 -c "import sys, time; sys.exit(0 if time.time() >= float('$until_ts') else 1)"; then say "time limit passed during a restart; stopping."; exit 0; fi
  say "exit code $code (memory stop or crash). Restarting in 20 seconds; finished runs are kept."; sleep 20
done
say "gave up after 100 attempts"; exit 4
