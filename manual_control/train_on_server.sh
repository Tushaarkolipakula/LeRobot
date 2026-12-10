#!/usr/bin/env bash
# Send your recorded demos to the GPU server and train a new model on them (runs there in tmux).
#
#   bash train_on_server.sh v1                 # all recordings + Siddharth's 50 box->tray demos
#   bash train_on_server.sh v1 --no-siddharth  # only your recordings
#   STEPS=30000 bash train_on_server.sh v2
#
# Watch:  ssh so101-gpu "tail -f <SO101_HOME>/logs/pipeline_v1.log"
# When it prints DONE, pick the model in the panel's Autopilot card and press Load.
set -euo pipefail
NAME="${1:?usage: bash train_on_server.sh <model_name> [--no-siddharth]}"
[[ "$NAME" =~ ^[a-z0-9_]+$ ]] || { echo "model name: lowercase letters, digits, _"; exit 1; }
SERVER="${SO101_SERVER:-so101-gpu}"                        # ssh alias of the GPU server
REMOTE="${SO101_REMOTE:-/mnt/disk2/tushaar/so101_system}"   # SO101_HOME on the server
PY="${SO101_PY:-/mnt/disk2/tushaar/envs/lerobot070/bin/python}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REC="$HERE/../recordings"
STEPS="${STEPS:-20000}"

EXTRA="--include-siddharth --offsets $REMOTE/offsets.json"
if [ "${2:-}" = "--no-siddharth" ]; then EXTRA=""; fi
if [ -n "$EXTRA" ]; then
  python3 - "$HERE/autopilot.json" <<'P' || exit 1
import json, sys
c = json.load(open(sys.argv[1]))
if not c.get("measured"):
    sys.exit("Calibration offsets not measured yet (Autopilot card, step 1). Needed to use Siddharth's demos.")
P
  scp -q "$HERE/autopilot.json" "$SERVER:$REMOTE/offsets.json"
fi

if [ -d "$REC" ]; then
  echo "Uploading recordings…"
  rsync -a --info=stats1 --exclude '*.partial' "$REC/" "$SERVER:$REMOTE/recordings/"
fi
ssh "$SERVER" "tmux has-session -t so101_train_$NAME 2>/dev/null" && { echo "A training called $NAME is already running"; exit 1; }
ssh "$SERVER" "cd $REMOTE && tmux new-session -d -s so101_train_$NAME \
  'SO101_HOME=$REMOTE $PY -u so101_train.py all --name $NAME --steps $STEPS $EXTRA 2>&1 | tee -a logs/pipeline_$NAME.log; exec bash'"
echo "Started training '$NAME' on the server (tmux so101_train_$NAME)."
echo "Progress: ssh $SERVER \"tail -f $REMOTE/logs/pipeline_$NAME.log\""
