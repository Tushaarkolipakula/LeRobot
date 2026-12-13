#!/usr/bin/env bash
# README step A3 in one go, inside Ubuntu (WSL or native):
#   uv + a Python 3.10 venv at ~/so101_control/.venv + LeRobot 0.4.4 (Feetech motors)
#   + permission for your user to open the arm's serial port and cameras.
# Safe to re-run. Touches no hardware.
set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/so101_control}"

if ! command -v uv >/dev/null 2>&1; then
  echo ">> installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo ">> creating venv in $VENV_DIR/.venv"
mkdir -p "$VENV_DIR"
cd "$VENV_DIR"
[ -d .venv ] || uv venv .venv --python 3.10
uv pip install --python .venv/bin/python "lerobot[feetech]==0.4.4"

echo ">> checking the install"
.venv/bin/python -c "import importlib.metadata as m; print('lerobot', m.version('lerobot'))"
.venv/bin/python -c "from lerobot.robots.so_follower import SO101Follower; print('SO-101 driver OK')"

if ! id -nG "$USER" | grep -qw dialout; then
  echo ">> adding $USER to dialout and video (needs your password)"
  sudo usermod -aG dialout,video "$USER"
  echo "!! Close and reopen Ubuntu (or run 'wsl --shutdown' in PowerShell) for this to take effect."
fi

echo
echo "Done. Next: find the port with lerobot-find-port, then calibration (README A3 and A4), using:"
echo "  source $VENV_DIR/.venv/bin/activate"
