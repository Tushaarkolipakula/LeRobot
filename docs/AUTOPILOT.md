# Autopilot: type a task, the arm does it

The panel's **Autopilot** card runs a **pi0.5** policy on the GPU server. Every 0.67 s, the laptop sends the
wrist-camera picture, the 6 joint angles and your task sentence. The server answers with the next 50 joint
targets (1.7 s at 30 fps). The panel carries out the first 20 of them, under all the panel's safety limits,
and then asks again.

The **Record demos** card and `train_on_server.sh` teach it new tasks:

```
record demos in the panel ──► train_on_server.sh <name> ──► pick <name> in Autopilot ──► type the task ──► Start
 (laptop, by hand, limp arm)     (GPU server, LoRA fine-tune)     (Model → Load)
```

What has been tested: `put the box in the pink tray` with Siddharth's model, live on the lab arm
(2026-12-10). It picked up the box and placed it in the tray; it needed one small nudge.

---

## 0. Once per laptop session

1. Panel running and **Connected** (README steps 3 and 9).
2. Nothing else: **the panel opens the SSH tunnel to the GPU server by itself** when it starts, and reopens
   it if the connection drops. The panel log shows *Opened the SSH tunnel to the GPU server (so101-gpu)*.
   The Autopilot card should show **● ready · model …**.
   (Other server: `--tunnel-host <ssh alias>`. Turn it off with `--no-tunnel`. Opening it by hand still works:
   `ssh -f -N -L 8770:127.0.0.1:8770 so101-gpu`.)

## 1. Run the box → tray task (Siddharth's model)

Siddharth recorded his 50 demos with **his own calibration of this same arm**, so his joint numbers are
shifted against ours. The panel adds these **calibration offsets** before sending to the model and subtracts
them from its answers. The lab arm's working offsets come in `manual_control/autopilot.json`:

| pan | lift | elbow | wrist flex | wrist roll | gripper |
|---|---|---|---|---|---|
| +13.2 | −7.0 | −14.2 | +9.8 | −98.1 | +1.0 |

If the arm only hovers in place, or **first step jump** is large in a dry run, the offsets are wrong.
Measure them again with the camera (the arm never moves; ~1 min):

```bash
cd ~/so101_control/manual_control && bash measure_offsets.sh
```
While it records, slowly move the **limp** arm by hand for 60 s: over the box, down near it, over to the
tray and back, higher and lower, gripper open and closed. Keep your hand **behind the wrist**, out of the camera's view.
The GPU server reads the arm's pose from each camera picture and compares it with what the motors report.
The script saves the offsets into the Autopilot card, clamped to the range in which Siddharth's demos
stay inside our arm's joint limits.

**Run it:**
1. Box and pink tray in front of the arm, as in the reference picture in the card (*1 · Calibration offsets*).
2. Hold the limp arm in the start pose, roughly: pan −13, shoulder −28, elbow −3, wrist flex +97 (bent fully
   down), roll +9, gripper closed.
3. **2 · Dry run**: the arm does not move, the model only predicts. **first step jump** should be small (under ~15°).
4. **Motors ON** (the arm holds where it is), hand near **Space**, then **3 · ▶ Start autopilot**.

**Safety while it runs:** it stops by itself when one move would be more than 25°, and after 60 s.
**Space / Esc / STOP / Hold / Park** stop it at once and the arm holds where it is. All panel limits still
apply (joint limits, speed cap, stall guard, gripper torque cap). *Steps per chunk* and *time limit* are
under *1 · Calibration offsets*; the 25° jump limit is `max_jump` in `autopilot.json`.

## 2. Teach it a new task

**Start pose (once):** every demo, and every Autopilot run, should start from the same arm pose, for example
stretched up so the wrist camera sees the whole table. Move the arm there (by hand while limp, or with keys
while holding) and press **Save as start pose** in the Record demos card. The card then shows
*✓ at the start pose* or how far away the arm is. **⤢ Go to start pose** (in both cards) turns the motors on in place and
drives the arm there slowly, at the panel's speed limit.

**Record** (Record demos card):
0. Press **⤢ Go to start pose**, then hold the arm with your hand. With *Go limp when I press Start* ticked
   (the default), **Start** asks you to confirm, then turns the motors off so you can guide it. Untick it to
   record with keys/gamepad while holding instead.
1. **Dataset**: a short name for the task, lowercase (`box_tray`, `cup_stack`).
   **Task**: the sentence you will type later (`stack the red cup on the blue cup`). Use **exactly the
   same sentence** for every demo of a task.
2. **Start**, then do the task by hand with the arm **limp**, smoothly, at the speed you want the robot to use.
   Keep your hand behind the wrist, out of the camera's view: the model learns from what the camera sees.
3. **Save** a good demo, **Discard** a bad one. Change the object's position a little between demos.
4. Aim for **30–50 demos per task** (each ~20–30 s). The card lists each dataset with its demos and minutes.

What is saved: `~/so101_control/recordings/<dataset>/episode_NNNNNN/`, with camera JPEGs and
`episode.json`. That file holds the joint positions at 30 fps, the actions, the task sentence and a copy of the
calibration. (A limp, hand-guided demo has no motor commands. Its action is the arm's position 2 frames later.)

**Train** (inside Ubuntu on the laptop):
```bash
cd ~/so101_control/manual_control
bash train_on_server.sh v1                 # all your recordings + Siddharth's 50 box→tray demos
bash train_on_server.sh v1 --no-siddharth  # only your recordings
bash train_on_server.sh v1 --no-siddharth --only black_box   # only these dataset folders (comma-separated)
STEPS=30000 bash train_on_server.sh v2     # longer (default 20000 steps ≈ 7–8 h)
ssh so101-gpu "tail -f /mnt/disk2/tushaar/so101_system/logs/pipeline_v1.log"   # progress
```
On the server, `so101_train.py`:
1. **Builds one LeRobot v3.0 dataset** from all recordings. Every frame is labelled with its task sentence.
   Siddharth's demos are converted to our calibration with the offsets.
2. **Pauses the policy server** (Autopilot is unavailable while training) and waits for enough free GPU memory.
3. **Fine-tunes pi0.5** with LoRA, starting from Siddharth's model. It uses MEAN_STD stats from the new dataset,
   frozen vision and a hard GPU-memory cap.
4. **Registers** the model in `registry.json` with its task sentences, then restarts the policy server.

It prints what it will train on (demos per task sentence) before starting. When it says *Started training*,
the laptop can be closed: everything runs on the server.

**Use it:** when the log says `DONE`, open the Autopilot card. Choose **v1** under Model, press **Load**
(about 1–2 min), type one of its task sentences (the box suggests them), press **⤢ Go to start pose**, then dry run
and start as above.
Models trained here use **our** calibration, so they need no offsets.

One model can know many tasks: record each task under its own sentence, then train once on all of them.

## 3. Pieces

| File | Where | What |
|---|---|---|
| `manual_control/control_panel.py` + `index.html` | laptop | panel, Autopilot (`Autopilot` class) and recorder (`DemoRecorder`) |
| `manual_control/autopilot.json` | laptop | task, offsets, limits (written by the card) |
| `manual_control/measure_offsets.sh` + `capture_samples.py` | laptop | camera-based offset measurement (read-only) |
| `manual_control/train_on_server.sh` | laptop | upload recordings, start training on the server |
| `policy_server/policy_server.py` | server | HTTP policy server: `/info`, `/models`, `/load`, `/act` (port 8770) |
| `policy_server/so101_train.py` | server | build dataset → train (LoRA) → register |
| `policy_server/capped_train.py` | server | `lerobot-train` with a GPU memory cap |
| `policy_server/pose_regressor.py` | server | camera pose reader for offset measurement |
| `policy_server/setup_server.sh` | server | one-time setup of a **new** server (the lab server is already set up) |

Other servers: set `SO101_SERVER` (ssh alias), `SO101_REMOTE` (server folder) and `SO101_PY` (server Python)
on the laptop before running the two laptop scripts.

## 4. Troubleshooting

| Symptom | Fix |
|---|---|
| Card: *policy server not reachable* | The message says why. *SSH tunnel: failed …*: check the laptop's internet and `ssh so101-gpu` working. *tunnel is open*: the policy server is not running. It is paused while a model trains; otherwise check `tmux ls` on the server for `so101_policy`. |
| Card: *still loading* | Loading takes 1–2 min after **Load** or after training. |
| Arm hovers / moves a little in place | Wrong offsets: `measure_offsets.sh`, then dry run. Large *first step jump* = wrong offsets or wrong start pose. |
| Stops with *model wanted an instant jump* | Start pose too far from the demos, or bad offsets. |
| Almost grabs, misses by a bit | Normal with someone else's demos: record 30–50 of your own and train (no offsets then). |
| Save says *no camera images* | The camera is not streaming: re-attach it (`usbipd attach --wsl --busid 1-2`) and restart the panel. |
| Training waits forever | `nvidia-smi`: something else holds the GPU. The log says *waiting for GPU*. |
