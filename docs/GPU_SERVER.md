# Running a policy (pi0.5) on a remote GPU server

> **Which route?** The panel's **Autopilot** (README parts C–F, [AUTOPILOT.md](AUTOPILOT.md)) is the route we use
> and that works on the real arm: `policy_server/setup_server.sh` sets it all up. Section 1 below (SSH key) is
> needed for it too. Sections 2–8 describe the **alternative**: LeRobot's own async-inference client/server
> (LeRobot 0.4.4, gRPC). It is kept for reference and was not used to run a task:
> **skip it unless you want to experiment.**

## How it fits together

```
 Laptop (WSL)                                     GPU server
 run_robot_client.py ── localhost:8082 ══ SSH tunnel ══► policy_server (LeRobot 0.4.4)
   │ reads joints + camera, sends them                       │ runs pi0.5 on the GPU
   └ moves the arm with the actions it gets back ◄───────────┘ sends back chunks of actions
```

The **robot client** runs on the laptop next to the arm. The **policy server** runs on the GPU.
They talk over gRPC through an SSH tunnel, so no ports need opening on the server.

A model only does useful work on **your** setup after being fine-tuned on demos recorded on
**your** arm and camera. `lerobot/pi05_base` is a starting point: on its own, expect the
arm to move without doing the task.

---

## 1. SSH access from the laptop (in Ubuntu/WSL)

Create a separate key just for this server, so you can revoke it on its own:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/so101_gpu -C "so101-laptop"   # no passphrase: press Enter twice
cat ~/.ssh/so101_gpu.pub        # copy this line
```

On the **server**, add that line to the trusted keys:

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo 'PASTE-THE-ssh-ed25519-LINE-HERE' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
```

Back on the laptop, give the server a short name in `~/.ssh/config`:

```
Host so101-gpu
    HostName <server-ip>
    User <server-user>
    IdentityFile ~/.ssh/so101_gpu
    IdentitiesOnly yes
    ServerAliveInterval 60
    ServerAliveCountMax 30
```

Test it with `ssh so101-gpu 'nvidia-smi'`. Never share or commit the private key (`~/.ssh/so101_gpu`).

---

## 2. Server environment (once)

```bash
ssh so101-gpu
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
mkdir -p ~/so101_inference && cd ~/so101_inference
uv venv .venv --python 3.10 && source .venv/bin/activate
uv pip install "lerobot[pi,async] @ git+https://github.com/huggingface/lerobot.git@v0.4.4"
```
Install from GitHub as shown. The PyPI package skips pi0/pi0.5's dependencies.

Check it:
```bash
python -c "import lerobot.async_inference.policy_server, lerobot.policies.pi05; print('OK')"
```

## 3. Hugging Face access and weights

(Only for this alternative. The Autopilot route needs no Hugging Face account.)
pi0.5 builds on Google's PaliGemma. Accept its license at
<https://huggingface.co/google/paligemma-3b-pt-224> first, then:

```bash
hf auth login                                  # a read token from huggingface.co/settings/tokens
hf download lerobot/pi05_base                  # about 14 GB, into ~/.cache/huggingface/hub
```
Check free disk space first (`df -h ~`).

## 4. Things to know about pi05_base ⚠

From its `config.json`:

| Input / output | Shape | What it means for the SO-101 |
|---|---|---|
| `observation.images.base_0_rgb` | 3×224×224 | Overhead/scene camera. Name a camera **`base_0_rgb`**. |
| `observation.images.left_wrist_0_rgb` | 3×224×224 | Wrist camera. Name it **`left_wrist_0_rgb`**. |
| `observation.images.right_wrist_0_rgb` | 3×224×224 | Not available on a single arm (expected to be treated as missing). |
| `observation.state` | 32 | The arm has 6 joints, padded to 32 by LeRobot (to be verified). |
| `action` | 32 | Only the first 6 values are used for the arm (to be verified). |

- **Camera names must match.** In the client's `--robot.cameras`, use the names above, not
  `top`/`wrist`.
- **GPU memory:** the checkpoint is stored in float32 (`"dtype": "float32"`), about 14 GB on the GPU.
  If the GPU is shared, run it in **bfloat16** (about 7 GB): make a copy of the checkpoint
  folder's small files with `"dtype": "bfloat16"` in `config.json`, and symlink `model.safetensors`
  so the 14 GB file isn't copied.
- A model you fine-tune yourself with LeRobot 0.4.4 (Part 2 of the official guide) needs no patching.

## 5. Start the policy server (server, terminal A)

```bash
ssh so101-gpu
cd ~/so101_inference && source .venv/bin/activate
python -m lerobot.async_inference.policy_server --host=127.0.0.1 --port=8082
```
Use `tmux` so it keeps running if SSH drops.

## 6. Tunnel the port (laptop/WSL, terminal B)

```bash
ssh -N -L 8082:localhost:8082 so101-gpu
```
Leave it running. It prints nothing.

## 7. Run the robot client (laptop/WSL, terminal C)

**Stop the control panel first:** only one program can use the arm's port.
Remove the camera cover, clear the area, and keep a hand on the power switch.
Ctrl+C stops the client and the arm goes limp, so be ready to catch it.

```bash
uv pip install --python ~/so101_control/.venv/bin/python "lerobot[feetech,async]==0.4.4"   # once
cd ~/so101-guide
~/so101_control/.venv/bin/python scripts/run_robot_client.py \
  --server_address=127.0.0.1:8082 \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=tushaar_so101_follower \
  --robot.cameras="{ left_wrist_0_rgb: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG} }" \
  --robot.max_relative_target=10 \
  --task="Pick up the red cube" \
  --policy_type=pi05 \
  --pretrained_name_or_path=<path-to-model-on-server> \
  --policy_device=cuda \
  --actions_per_chunk=50 --chunk_size_threshold=0.5 --aggregate_fn_name=weighted_average
```
- `--robot.max_relative_target=10` limits how far a joint may move per step. Keep it for first runs.
- `fourcc: MJPG` (supported by LeRobot 0.4.4's `OpenCVCameraConfig`) avoids green, broken frames over
  WSL's USB link. See TROUBLESHOOTING.
- `<path-to-model-on-server>` is the snapshot folder, for example
  `~/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/<hash>`, or your bf16 copy.

## 8. Make it actually pick things up

Record about 50 demonstrations of one task on your arm, then fine-tune from `lerobot/pi05_base`
on the server with `lerobot-train` (`--policy.type=pi05 --policy.pretrained_path=lerobot/pi05_base`).
`lerobot-record` expects a teleoperator, normally a leader arm. Without one, record and train with this
repo's panel instead (README parts D and E).
