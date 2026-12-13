#!/usr/bin/env bash
# Install the shared calibration of OUR lab SO-101 arm, so every laptop uses the exact same
# numbers and nobody has to recalibrate (which would overwrite the values in the motors).
#
#   bash scripts/install_calibration.sh            # install calibration/tushaar_so101_follower.json
#   bash scripts/install_calibration.sh --force    # replace a different existing file (old one is backed up)
#
# Also installs that arm's Autopilot offsets for the box->tray model (only if the panel has no settings yet).
# Touches no hardware. Only for the lab arm: if you have your own arm, calibrate it yourself (README A4).
set -euo pipefail

ID="tushaar_so101_follower"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$HERE/calibration/$ID.json"
DEST_DIR="$HOME/.cache/huggingface/lerobot/calibration/robots/so_follower"
DEST="$DEST_DIR/$ID.json"

AP="$HERE/manual_control/autopilot.json"
if [ ! -f "$AP" ]; then
  cp "$HERE/calibration/$ID.autopilot.json" "$AP"
  echo "Installed the lab arm's Autopilot offsets: $AP"
fi

[ -f "$SRC" ] || { echo "Missing $SRC"; exit 1; }
mkdir -p "$DEST_DIR"

if [ -f "$DEST" ]; then
  if cmp -s "$SRC" "$DEST"; then
    echo "Already installed and identical: $DEST"
    exit 0
  fi
  if [ "${1:-}" != "--force" ]; then
    echo "A DIFFERENT calibration already exists at:"
    echo "  $DEST"
    echo "Not overwriting it. Re-run with --force to replace it (the old file is backed up)."
    exit 1
  fi
  BACKUP="$DEST.backup_$(date +%Y%m%d_%H%M%S)"
  cp "$DEST" "$BACKUP"
  echo "Backed up the old file to $BACKUP"
fi

cp "$SRC" "$DEST"
echo "Installed the lab arm calibration:"
echo "  $DEST"
echo "Use  --id $ID  (or --robot.id=$ID) in every command. Do NOT run lerobot-calibrate on the lab arm."
