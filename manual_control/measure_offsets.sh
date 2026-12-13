#!/usr/bin/env bash
# Measure the calibration offsets for Siddharth's box->tray model with the camera (read-only, the arm never moves).
#
# Panel running and connected, arm LIMP. When it says "move", slowly move the arm by hand for 60 s over the
# table the way the task goes: above the box, down to it, over to the tray, higher and lower, gripper open
# and closed. Keep your hand behind the wrist, out of the camera.
#
#   bash measure_offsets.sh            # 60 s
#   SECONDS_REC=90 bash measure_offsets.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SERVER="${SO101_SERVER:-so101-gpu}"                        # ssh alias of the GPU server
REMOTE="${SO101_REMOTE:-/mnt/disk2/tushaar/so101_system}"   # SO101_HOME on the server
if [ "$REMOTE" = /mnt/disk2/tushaar/so101_system ]; then PY=/mnt/disk2/tushaar/envs/lerobot070/bin/python  # lab server
else PY="$REMOTE/env/bin/python"; fi                          # where setup_server.sh puts it
PY="${SO101_PY:-$PY}"
RUN="offsets_$(date +%Y%m%d_%H%M%S)"
OUT="$HERE/../offset_samples/$RUN"

if [ -n "${SAMPLES:-}" ]; then OUT="$(cd "$SAMPLES" && pwd)"; RUN="$(basename "$OUT")"
else python3 "$HERE/capture_samples.py" --seconds "${SECONDS_REC:-60}" --out "$OUT"; fi
echo "Estimating on the GPU server…"
ssh "$SERVER" "mkdir -p $REMOTE/offset_samples"
rsync -a "$OUT/" "$SERVER:$REMOTE/offset_samples/$RUN/"
ssh "$SERVER" "cd $REMOTE && $PY pose_regressor.py estimate --model models/pose_regressor.pt --samples offset_samples/$RUN" | tee "$OUT/estimate.txt"
scp -q "$SERVER:$REMOTE/offset_samples/$RUN/offsets_estimate.json" "$OUT/"
python3 - "$OUT/offsets_estimate.json" <<'P'
import json, sys, urllib.request
r = json.load(open(sys.argv[1]))
# Offsets for which Siddharth's 50 demos stay inside OUR calibrated joint limits (computed from his data).
# Outside these the model would ask for poses our arm cannot reach, so the camera estimate is clamped into them.
FEASIBLE = {"shoulder_pan": (-57, 44), "shoulder_lift": (-7, 9), "elbow_flex": (-23, -1),
            "wrist_flex": (2, 120), "wrist_roll": (-120, 23), "gripper": (-48, 1)}
off = {}
print("\nOffsets (model = ours + offset):   camera estimate -> used")
for j, v in r["offsets"].items():
    lo, hi = FEASIBLE[j]
    off[j] = round(min(hi, max(lo, v)), 1)
    note = "" if off[j] == v else f"  (clamped into {lo}..{hi})"
    print(f"  {j:14s} {v:+7.1f} -> {off[j]:+7.1f}   spread {r['spread_iqr'][j]:.1f}{note}")
if r["n"] < 100:
    sys.exit("Too few samples; record longer.")
body = json.dumps({"offsets": off}).encode()
req = urllib.request.Request("http://127.0.0.1:8765/api/ap/config", body, {"Content-Type": "application/json"})
print("Saved into the Autopilot settings." if json.loads(urllib.request.urlopen(req).read()).get("ok") else "Could not save; enter them in the card.")
P
