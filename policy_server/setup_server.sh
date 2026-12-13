#!/usr/bin/env bash
# One-time setup of the Autopilot side on a GPU server (Linux, NVIDIA GPU with 16 GB or more; tested on 24 GB).
# The lab server is already set up; run this only for a NEW server.
#
#   git clone https://github.com/Tushaarkolipakula/LeRobot && cd LeRobot/policy_server
#   SO101_HOME=~/so101_system bash setup_server.sh
#
# It: creates a LeRobot 0.7.0 env, downloads Siddharth's box->tray model + its 50-demo dataset, trains the
# camera pose reader (for measure_offsets.sh, ~20 min), writes registry.json, starts the policy server in tmux.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export SO101_HOME="${SO101_HOME:?set SO101_HOME to a folder with ~40 GB free, e.g. ~/so101_system}"
mkdir -p "$SO101_HOME"; SO101_HOME="$(cd "$SO101_HOME" && pwd)"   # full path: the laptop needs it
SO101_ENV="${SO101_ENV:-$SO101_HOME/env}"
export HF_HOME="${HF_HOME:-$SO101_HOME/hf_home}" UV_CACHE_DIR="${UV_CACHE_DIR:-$SO101_HOME/uv_cache}"
export TORCH_HOME="${TORCH_HOME:-$SO101_HOME/torch_home}"
PY="$SO101_ENV/bin/python"

missing=(); for c in git curl tmux rsync nvidia-smi; do command -v $c >/dev/null || missing+=($c); done
[ ${#missing[@]} = 0 ] || { echo "Install these first: ${missing[*]}  (Ubuntu: sudo apt install git curl tmux rsync; nvidia-smi comes with the NVIDIA driver)"; exit 1; }

mkdir -p "$SO101_HOME"/{models,datasets,recordings,runs,logs,offset_samples,box_tray}
cp "$HERE"/{policy_server.py,so101_train.py,so101_test.py,pose_regressor.py,capped_train.py} "$SO101_HOME/"

echo "== 1/5 Python env (LeRobot 0.7.0 with pi0.5, datasets, training, LoRA)"
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
[ -x "$PY" ] || uv venv --python 3.12 "$SO101_ENV"
uv pip install --python "$PY" "lerobot[pi,remote,dataset,training,peft]==0.7.0" av
"$PY" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available: install a torch build that matches your driver'; print('GPU:', torch.cuda.get_device_name(0))"

echo "== 2/5 Download Siddharth's box->tray model and dataset"
"$SO101_ENV/bin/hf" download SiddharthMaramreddy/pi05_so101_box_tray --exclude "checkpoints/*" --local-dir "$SO101_HOME/box_tray/model"
"$SO101_ENV/bin/hf" download SiddharthMaramreddy/so101_box_tray --repo-type dataset --local-dir "$SO101_HOME/box_tray/dataset"

echo "== 3/5 Registry of models the panel can load"
[ -f "$SO101_HOME/registry.json" ] || sed "s#__SO101_HOME__#$SO101_HOME#g" "$HERE/registry.example.json" > "$SO101_HOME/registry.json"

echo "== 4/5 Train the camera pose reader (used by measure_offsets.sh)"
cd "$SO101_HOME"
[ -f models/pose_regressor.pt ] || "$PY" pose_regressor.py train --gpu-fraction 0.6 --dataset box_tray/dataset --out models/pose_regressor.pt

echo "== 5/5 Start the policy server (tmux so101_policy, port 8770; first start also caches the tokenizer)"
tmux kill-session -t so101_policy 2>/dev/null || true
tmux new-session -d -s so101_policy "cd $SO101_HOME && HF_HOME=$HF_HOME $PY -u policy_server.py --registry registry.json 2>&1 | tee -a logs/policy_server.log; exec bash"
echo
echo "Done. Check in ~2 min:  curl -s localhost:8770/info"
echo "Now run this line in Ubuntu ON THE LAPTOP, then open a new Ubuntu window:"
echo "  echo 'export SO101_REMOTE=$SO101_HOME SO101_PY=$PY' >> ~/.bashrc"
echo "(If the server is not called so101-gpu in the laptop's ~/.ssh/config, also export SO101_SERVER=<its name>.)"
echo "After a server reboot, run this script again: it skips what is already there and starts the policy server."
