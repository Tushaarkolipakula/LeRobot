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

1. Attach **both cameras** to Ubuntu, with an Ubuntu window open (PowerShell; the busids are in `usbipd list`):
   `usbipd attach --wsl --busid 1-1` (arm), `usbipd attach --wsl --busid 1-2` (wrist camera),
   `usbipd attach --wsl --busid 1-3` (front camera, Lenovo FHD Webcam). New camera: once, in an **admin**
   PowerShell, `usbipd bind --busid <busid>` first.
   The panel finds them itself and prints `cameras: wrist = /dev/video0, front = /dev/video2`: the gripper camera
   (USB2.0_CAM1) is **wrist**, the other one **front**. Override: `--camera wrist=/dev/video0 --camera front=/dev/video2`.
2. Panel running and **Connected** (README parts A and B).
3. Nothing else: **the panel opens the SSH tunnel to the GPU server by itself** when it starts, and reopens
   it if the connection drops. The panel log shows *Opened the SSH tunnel to the GPU server (so101-gpu)*.
   The Autopilot card should show **● ready · model …**.
   (Other server: `--tunnel-host <ssh alias>`. Turn it off with `--no-tunnel`. Opening it by hand still works:
   `ssh -f -N -L 8770:127.0.0.1:8770 so101-gpu`.)

## 1. Run the box → tray task (Siddharth's model, our lab arm only)

> **Another arm?** Skip to section 2. This model and its offsets belong to our arm. Yours needs its own demos.

Siddharth recorded his 50 demos with **his own calibration of this same arm**, so his joint numbers are
shifted against ours. The panel adds these **calibration offsets** before sending to the model and subtracts
them from its answers. `scripts/install_calibration.sh` installs the lab arm's working offsets:

| pan | lift | elbow | wrist flex | wrist roll | gripper |
|---|---|---|---|---|---|
| +13.2 | −7.0 | −14.2 | +9.8 | −98.1 | +1.0 |

If the arm only hovers in place, or **first step jump** is large in a dry run, the offsets are wrong.
Measure them again with the camera (the arm never moves; ~1 min):

```bash
cd ~/so101-guide/manual_control && bash measure_offsets.sh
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

**Before Start**, the card checks the arm is within 6° of the start pose your demos began at (*✓ at the start
pose*); otherwise press **⤢ Go to start pose**. Put the objects where they were in the demos: the model only knows
those scenes. **speed °/s** (default 50) is the Autopilot's own speed cap: hand-guided demos move at 40–70°/s, and
replaying them at the 25°/s jog speed makes the arm lag behind the model. **grip lead** (default 15 steps = 0.5 s)
opens the gripper that much earlier than the model planned (closing stays on time), so the fingers are open
before they reach the object.

**Safety while it runs:** it stops by itself when one move would be more than 25°, and after 60 s.
**Space / Esc / STOP / Hold / Park** stop it at once and the arm holds where it is. All panel limits still
apply (joint limits, speed cap, stall guard, gripper torque cap). *Steps per chunk* and *time limit* are
next to speed and grip lead; the 25° jump limit is `max_jump` in `autopilot.json`.

## 2. Teach it a new task

**Two cameras, like LIBERO.** LIBERO gives the model a wrist camera *and* an agent-view camera that sees
the whole scene. Here: **wrist** (on the gripper: fine detail for grasping) and **front** (a webcam that sees the
whole table: where things are). Every demo records every connected camera, the dataset gets
`observation.images.wrist` + `observation.images.front`, and the Autopilot sends both pictures. Mount the front
camera firmly: if it moves, models trained before see a different scene.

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

What is saved: `~/so101-guide/recordings/<dataset>/episode_NNNNNN/`, with camera JPEGs and
`episode.json`. That file holds the joint positions at 30 fps, the actions, the task sentence and a copy of the
calibration. (A limp, hand-guided demo has no motor commands. Its action is the arm's position 2 frames later.)

**Train from the panel** (*Train on GPU* card): tick the dataset(s), check the model name (`v2`, …),
choose the *Quality* (**12 hours**, **Best**, **Faster** or **Quick**), leave *Start from* on **Automatic**,
press **⇪ Send to GPU & train** and confirm. The card shows the upload, then the server's progress
(`step/total [time left]`) every 30 s, and *✓ finished* at the end. The laptop may be closed once it says
*training on the GPU server*; reopen the panel later to see where it is.

**Cameras in training:** a model uses every camera its demos were recorded with. Demos recorded before the
front camera (wrist only) are **skipped** in a two-camera training, so keep two-camera demos in their own
dataset (e.g. `black_box2`). The card shows the cameras of each dataset (`70× wrist`, `40× wrist + front`).
lerobot-train keeps the starting model's list of cameras, so `so101_train.py` starts from a copy of the
starting model (same weights) whose config lists both cameras; otherwise the front camera would be silently ignored.

**Train from the terminal** (same thing, inside Ubuntu on the laptop):
```bash
cd ~/so101-guide/manual_control
bash train_on_server.sh v1                 # all your recordings + Siddharth's 50 box→tray demos
bash train_on_server.sh v1 --no-siddharth  # only your recordings
bash train_on_server.sh v1 --no-siddharth --only black_box   # only these dataset folders (comma-separated)
PASSES=2 bash train_on_server.sh v2        # shorter (default: 4 passes over the demos)
HOURS=12 bash train_on_server.sh v2        # fit into 12 h: every new demo about twice + some it already knows
START=fresh bash train_on_server.sh v2     # start from the original box model instead of your newest one
ssh so101-gpu "tail -f $SO101_REMOTE/logs/pipeline_v1.log"   # progress (lab: SO101_REMOTE=/mnt/disk2/tushaar/so101_system)
```
On the server, `so101_train.py`:
1. **Plans:** picks the starting model (your newest one with the same cameras and one of the tasks; the first time,
   Siddharth's) and keeps some demos out of training for the test. If you recorded every sentence in each layout, it
   keeps whole layouts aside; otherwise 5% of each task.
2. **Builds one LeRobot v3.0 dataset** from the other demos. Every frame is labelled with its task sentence. Glitched
   joint readings are repaired and long pauses cut.
   Siddharth's demos are converted to our calibration with the offsets.
   Cameras: every camera of the selected demos (`--cameras wrist` to force wrist only).
3. **Pauses the policy server** (Autopilot is unavailable while training) and waits for enough free GPU memory.
4. **Fine-tunes pi0.5** with LoRA: frozen vision, a hard GPU-memory cap, varied pictures and sentences, stats from the
   new dataset (QUANTILES for the joint state, MEAN_STD for the actions). If it is killed halfway, it carries on from its
   last checkpoint.
5. **Tests** the last 4 checkpoints and the starting model on the demos it kept out (`so101_test.py`: distance to the
   demo's path and grasp, and whether the right sentence wins) and keeps the best checkpoint.
6. **Registers** the model in `registry.json` with its task sentences, cameras and score. It becomes the default, unless
   the model it started from scored better. Then the policy server restarts and loads the default.

It prints what it will train on (demos per task sentence) before starting. When it says *Started training*,
the laptop can be closed: everything runs on the server.

**Use it:** when the log says `DONE` (card: *✓ finished*), the default model is already loading on the server
(about 2 min): the new one, unless the old one scored better. The Autopilot card shows *model v2 · cameras: wrist + front*. (For an older model: choose it under
Model and press **Load**.) Then type one of its task sentences (the box suggests them), press **⤢ Go to start pose**, then dry run
and start as above.
Models trained here use **our** calibration, so they need no offsets.

One model can know many tasks: record each task under its own sentence, then train once on all of them.

## 3. Pieces

| File | Where | What |
|---|---|---|
| `manual_control/control_panel.py` + `index.html` | laptop | panel, Autopilot (`Autopilot` class) and recorder (`DemoRecorder`) |
| `manual_control/autopilot.json` | laptop | task, offsets, limits (written by the card, not in the repo) |
| `manual_control/measure_offsets.sh` + `capture_samples.py` | laptop | camera-based offset measurement (read-only) |
| `manual_control/train_on_server.sh` | laptop | upload recordings, start training on the server |
| `policy_server/policy_server.py` | server | HTTP policy server: `/info`, `/models`, `/load`, `/act` (port 8770) |
| `policy_server/so101_train.py` | server | plan → build dataset → train (LoRA) → test → register |
| `policy_server/so101_test.py` | server | scores models on demos they never trained on; `--same-scene` tests whether the sentence decides the object |
| `policy_server/capped_train.py` | server | `lerobot-train` with a GPU memory cap + picture and sentence variation |
| `policy_server/pose_regressor.py` | server | camera pose reader for offset measurement |
| `policy_server/setup_server.sh` | server | one-time setup of a **new** server (the lab server is already set up) |

Other servers: on the laptop, set `SO101_REMOTE` (the `SO101_HOME` folder on the server) in `~/.bashrc`, and
`SO101_SERVER` if its ssh alias is not `so101-gpu`. `SO101_PY` is only needed if you put the server's Python env
somewhere else than `$SO101_REMOTE/env`.

## 4. Troubleshooting

| Symptom | Fix |
|---|---|
| Card: *policy server not reachable* | The message says why. *SSH tunnel: failed …*: check the laptop's internet and `ssh so101-gpu` working. *tunnel is open*: the policy server is not running. It is paused while a model trains; otherwise check `tmux ls` on the server for `so101_policy`. After a server reboot, run `setup_server.sh` again (not on the lab server). |
| Card: *still loading* | Loading takes 1–2 min after **Load** or after training. |
| Arm hovers / moves a little in place | Wrong offsets: `measure_offsets.sh`, then dry run. Large *first step jump* = wrong offsets or wrong start pose. |
| Stops with *model wanted an instant jump* | Start pose too far from the demos, or bad offsets. |
| Almost grabs, misses by a bit | Normal with someone else's demos: record 30–50 of your own and train (no offsets then). |
| Save says *no images from camera(s) …* | That camera is not streaming: re-attach it (`usbipd attach --wsl --busid 1-2` wrist, `1-3` front) and restart the panel. |
| Autopilot: *trained with camera(s) wrist, front, but front is not connected* | Attach the front camera, restart the panel. |
| Arm goes somewhere else entirely | Not at the start pose, or the objects / front camera are not where they were in the demos. |
| Gripper bumps the object | Raise **grip lead** (20–25). |
| Training waits forever | `nvidia-smi`: something else holds the GPU. The log says *waiting for GPU*. |
