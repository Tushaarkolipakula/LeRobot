#!/usr/bin/env bash
# Send your recorded demos to the GPU server and train a new model on them (runs there in tmux).
# Once it prints "Started training", the laptop can be closed: training runs on the server.
#
#   bash train_on_server.sh v1                                  # all recordings + Siddharth's 50 box->tray demos
#   bash train_on_server.sh v1 --no-siddharth                   # all your recordings only
#   bash train_on_server.sh v1 --no-siddharth --only black_box  # only these dataset folders (comma-separated)
#   PASSES=2 bash train_on_server.sh v2                         # shorter: go through the demos 2x instead of 4x
#   HOURS=12 bash train_on_server.sh v2                         # fit into 12 h: all new demos + some it already knows
#   START=fresh bash train_on_server.sh v2                      # start from the original box model (default: auto = our
#                                                               # newest fitting model; or the name of a model)
#   STEPS=30000 bash train_on_server.sh v2                      # a fixed number of steps
# Cameras: every camera the selected demos were recorded with (wrist + front). Demos missing one are skipped,
# so put two-camera demos in their own dataset folder (e.g. black_box2) and pick it with --only.
#
# Watch:  ssh so101-gpu "tail -f <SO101_HOME>/logs/pipeline_v1.log"
# When it prints DONE, pick the model in the panel's Autopilot card and press Load.
set -euo pipefail
NAME="${1:?usage: bash train_on_server.sh <model_name> [--no-siddharth] [--only dataset1,dataset2]}"
[[ "$NAME" =~ ^[a-z0-9_]+$ ]] || { echo "model name: lowercase letters, digits, _"; exit 1; }
shift
SERVER="${SO101_SERVER:-so101-gpu}"                        # ssh alias of the GPU server
REMOTE="${SO101_REMOTE:-/mnt/disk2/tushaar/so101_system}"   # SO101_HOME on the server
if [ "$REMOTE" = /mnt/disk2/tushaar/so101_system ]; then PY=/mnt/disk2/tushaar/envs/lerobot070/bin/python  # lab server
else PY="$REMOTE/env/bin/python"; fi                          # where setup_server.sh puts it
PY="${SO101_PY:-$PY}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REC="$HERE/../recordings"
PASSES="${PASSES:-4}"; START="${START:-auto}"; HOURS="${HOURS:-0}"; STEPS="${STEPS:-0}"
[[ "$PASSES" =~ ^[0-9.]+$ && "$HOURS" =~ ^[0-9.]+$ && "$START" =~ ^[A-Za-z0-9_]+$ && "$STEPS" =~ ^[0-9]+$ ]] || { echo "bad PASSES, HOURS, START or STEPS"; exit 1; }

SIDDHARTH=1
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-siddharth) SIDDHARTH=0 ;;
    --only) ONLY="${2:?--only needs dataset names, e.g. --only black_box}"; shift ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
  shift
done

EXTRA=""
if [ -n "$ONLY" ]; then
  for d in ${ONLY//,/ }; do
    [ -d "$REC/$d" ] || { echo "No recordings folder '$d' in $REC"; exit 1; }
  done
  EXTRA="--datasets ${ONLY//,/ }"
fi

# Show what will be trained
python3 - "$REC" "$ONLY" "$SIDDHARTH" <<'P'
import collections, glob, json, os, sys
rec, only, sid = sys.argv[1], [d for d in sys.argv[2].split(",") if d], sys.argv[3] == "1"
tasks, cams_of = collections.Counter(), {}
for f in glob.glob(os.path.join(rec, "*", "episode_*", "episode.json")):
    if only and f.split(os.sep)[-3] not in only:
        continue
    m = json.load(open(f))
    cams = tuple(m.get("cameras") or ["wrist"])
    tasks[(m["task"], cams)] += 1
if not tasks:
    sys.exit("No demos selected")
every = sorted({c for (_, cams) in tasks for c in cams}, key=lambda c: (c != "wrist", c != "front", c))
print(f"Training on (cameras: {' + '.join(every)}):")
for (t, cams), c in tasks.most_common():
    note = "" if set(every) <= set(cams) else f"   <- SKIPPED: recorded with {' + '.join(cams)} only"
    print(f"  {c:4d} demos  '{t}'{note}")
if sid and every == ["wrist"]:
    print("    50 demos  'put the box in the pink tray'  (Siddharth's)")
elif sid:
    print("  (Siddharth's 50 demos left out: they have only the wrist camera)")
if all(not set(every) <= set(cams) for (_, cams) in tasks):
    sys.exit("No demo has every camera")
P

# Is the server ready? Check before the upload, not after it
code=0; ssh -n "$SERVER" "test -x '$PY' && test -f '$REMOTE/so101_train.py'" || code=$?
if [ $code = 255 ]; then echo "Cannot reach the GPU server '$SERVER' over ssh."; exit 1
elif [ $code != 0 ]; then
  echo "The training software is not on $SERVER (looked for $PY and $REMOTE/so101_train.py)."
  echo "Run policy_server/setup_server.sh there. On the laptop, SO101_REMOTE must be its SO101_HOME folder."; exit 1
fi

if [ "$SIDDHARTH" = 1 ]; then
  python3 - "$HERE/autopilot.json" <<'P' || exit 1
import json, sys
c = json.load(open(sys.argv[1]))
if not c.get("measured"):
    sys.exit("Calibration offsets not measured yet (Autopilot card, step 1). Needed to use Siddharth's demos.")
P
  scp -q "$HERE/autopilot.json" "$SERVER:$REMOTE/offsets.json"
  EXTRA="$EXTRA --include-siddharth --offsets $REMOTE/offsets.json"
fi

if [ -d "$REC" ]; then
  echo "Uploading recordings…"
  rsync -a --info=stats1 --exclude '*.partial' "$REC/" "$SERVER:$REMOTE/recordings/"
fi
ssh "$SERVER" "tmux has-session -t so101_train_$NAME 2>/dev/null" && { echo "A training called $NAME is already running"; exit 1; }

# A fresh log per run: an older one is kept with a timestamp.
ssh "$SERVER" 'bash -s' -- "$REMOTE" "$NAME" <<'S'
cd "$1/logs" && for f in "pipeline_$2.log" "console_$2.log"; do
  if [ -f "$f" ]; then mv "$f" "$f.$(date +%Y%m%d_%H%M%S)"; fi
done
S
# pipeline_<name>.log: the steps. console_<name>.log: everything printed (video encoder output, errors).
ssh "$SERVER" "cd $REMOTE && tmux new-session -d -s so101_train_$NAME \
  'SO101_HOME=$REMOTE $PY -u so101_train.py all --name $NAME --passes $PASSES --hours $HOURS --init $START --steps $STEPS $EXTRA 2>&1 | tee -a logs/console_$NAME.log; exec bash'"
echo "Started training '$NAME' on the server (tmux so101_train_$NAME). You can close the laptop now."
echo "Progress: ssh $SERVER \"tail -f $REMOTE/logs/pipeline_$NAME.log\""
