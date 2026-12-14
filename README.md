<div align="center">

# 🦾 SO-101 Autopilot

### Type a sentence. Press a button. The robot arm does the task.

**Teach a LeRobot SO-101 arm a new task by showing it 30–50 times,<br>train a pi0.5 vision-language-action model on a GPU, then watch it work on its own.<br>All from one browser tab. No leader arm.**

![LeRobot](https://img.shields.io/badge/LeRobot-0.4.4%20laptop%20·%200.7.0%20GPU-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black)
![Model](https://img.shields.io/badge/policy-π0.5%20%2B%20LoRA-8a2be2?style=for-the-badge)
![Platform](https://img.shields.io/badge/Windows%2011-WSL2%20Ubuntu-0078d4?style=for-the-badge&logo=windows)
![No leader arm](https://img.shields.io/badge/leader%20arm-not%20needed-2ea44f?style=for-the-badge)

<img src="docs/img/panel.png" alt="The SO-101 control panel: six joint cards, Autopilot and Record demos" width="100%">

<sub>The control panel (simulation mode). Every joint live at 50 Hz · Autopilot · demo recorder · one-click GPU training.</sub>

</div>

---

## ✨ What you get

| | |
|---|---|
| 🎮 **Drive the arm from a browser** | All 6 joints with keys, gamepad, sliders or saved poses. Torque on/off per motor, strength limits, Park, a big STOP. |
| 🎥 **Two cameras, like LIBERO** | A **wrist** camera for grasping detail and a **front** camera that sees the whole table. Both are recorded and both feed the model. |
| ✋ **Record demos by hand** | The arm goes limp, you guide it through the task, press Save. 30 fps joints + images, in LeRobot format. |
| 🚀 **Train on a GPU in one click** | *Send to GPU & train* uploads your demos and fine-tunes **π0.5** (LoRA) on a remote server. Close the laptop and come back to a new model. |
| 🤖 **Autopilot** | Pick the model, type `pick up the black box`, press Start. The model sees the cameras and moves the arm, under the panel's safety layer. |
| 🛡️ **Safety first** | Joint limits, speed cap, stall and overload guards, dead-man stop, max-jump check, time limit. Space stops everything. |

```mermaid
flowchart LR
    A["✋ Record demos<br/>arm limp, guide by hand"] --> B["⇪ Send to GPU<br/>one button"]
    B --> C["🧠 Fine-tune π0.5<br/>LoRA, ~8–12 h"]
    C --> D["🤖 Autopilot<br/>type the task, press Start"]
    D -.->|misses? record more demos| A
```

<p align="center"><img src="docs/img/cards.png" width="100%" alt="The three learning cards: Record demos, Train on GPU, Autopilot"><br>
<sub>Record → Train → Autopilot, from our own panel while a model is being prepared on the GPU server (buttons are grey because the arm is unplugged).</sub></p>

> **Tried on a real arm.** With [Siddharth's box→tray model](https://huggingface.co/SiddharthMaramreddy/pi05_so101_box_tray)
> and camera-measured calibration offsets, our arm picked up a box and put it in the tray (after one small nudge).
> Our newest model, trained on our own demos, goes to the object you name **63%** of the time in tests on recordings ([results](#-our-results));
> it has no counted runs on the arm yet. Read [What we learned](#-what-we-learned-the-hard-way) before your first run: it saves hours.

---

## 🗺️ How it fits together

```mermaid
flowchart LR
    subgraph LAPTOP["💻 Windows laptop"]
        BR["🌐 Browser<br/>localhost:8765"]
        subgraph WSL["🐧 WSL2 Ubuntu · LeRobot 0.4.4"]
            CP["control_panel.py<br/>50 Hz safety loop · recorder · Autopilot"]
        end
    end
    ARM["🦾 SO-101 arm"]
    W["📷 wrist cam"]
    F["📷 front cam"]
    subgraph GPU["🖥️ GPU server · LeRobot 0.7.0"]
        PS["policy_server.py<br/>π0.5, port 8770"]
        TR["so101_train.py<br/>dataset → LoRA → registry"]
    end
    BR <--> CP
    CP <-->|USB via usbipd| ARM
    W -->|USB| CP
    F -->|USB| CP
    CP <==>|SSH tunnel, opened by the panel| PS
    CP -->|rsync demos| TR
    TR -->|new model| PS
```

The laptop does everything that touches the robot. The GPU server only thinks: it gets the camera
pictures and joint angles, and sends back the next ~1.7 s of motion. The panel opens the SSH tunnel to it by itself.

---

## 🧭 Contents

| Part | What | Time |
|---|---|---|
| **[A. Set up the laptop](#a-set-up-the-laptop)** | WSL, USB, LeRobot, calibration, health check | ~30 min, once |
| **[B. Drive the arm](#b-drive-the-arm-with-the-panel)** | the control panel, keys, poses, safety | 10 min |
| **[C. Set up the GPU server](#c-set-up-the-gpu-server)** | SSH key, one setup script | ~1 h, once |
| **[D. Teach a task](#d-teach-it-a-task-record-demos)** | record 30–50 demos | ~30 min per task |
| **[E. Train](#e-train-a-model)** | one button, then wait | 8–12 h, unattended |
| **[F. Autopilot](#f-autopilot)** | type the task, press Start | 1 min |
| [What we learned](#-what-we-learned-the-hard-way) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Repo layout](#-repository-layout) | | |

---

## A. Set up the laptop

<details open>
<summary><b>What you need</b></summary>

**Hardware**
- An assembled **SO-101 follower arm** (Feetech STS3215 motors) with its **12 V power supply** and a **USB data cable**.
  Assembly: <https://huggingface.co/docs/lerobot/so101>
- A small **wrist camera** on the gripper (remove its black cover!) and a **USB webcam** for the front view.
- For parts C, E and F: a **Linux GPU server** you can SSH into (NVIDIA, 16 GB or more). Without one you can still do A, B and D.
- Optional: an Xbox-style **gamepad**.

**Software:** Windows 10/11 with **WSL 2** (native Ubuntu works too: skip A1 and A2), and Chrome or Edge.

> ⚠️ **Every session:** clear space around the arm, keep a hand near the power switch, start slow.
> Pulling the 12 V plug is always the hard stop.

</details>

### A1. Install WSL (Ubuntu)

In **PowerShell as Administrator**:
```powershell
wsl --install -d Ubuntu
wsl --update          # USB cameras need a recent WSL
```
Reboot if asked, open **Ubuntu** from the Start menu, create a user. *"In Ubuntu"* below means in that terminal.

### A2. Give Ubuntu the arm and cameras over USB

WSL can't see USB devices until you share them with **usbipd-win**.

```powershell
winget install --interactive --exact dorssel.usbipd-win     # once, as Administrator
usbipd list                                                 # find the BUSIDs
```
| Device | Looks like | Ours |
|---|---|---|
| 🦾 arm controller | `USB-Enhanced-SERIAL CH343 (COM3)` | `1-1` |
| 📷 wrist camera | `USB2.0_CAM1` | `1-2` |
| 📷 front camera | e.g. `Lenovo FHD Webcam` | `1-3` |

Share each one **once** (Administrator), then attach it **every session** (normal PowerShell, with an Ubuntu window open):
```powershell
usbipd bind --busid 1-1            # once per device: also 1-2, 1-3
usbipd attach --wsl --busid 1-1    # every session: also 1-2, 1-3
```
Check in Ubuntu: `ls /dev/ttyACM* /dev/video*` shows `/dev/ttyACM0` (arm) and `/dev/video0`, `/dev/video2` (cameras).

> 💡 *"There is no WSL 2 distribution running"* means no Ubuntu window is open: open one and attach again.

### A3. Install LeRobot 0.4.4

In Ubuntu:
```bash
cd ~ && git clone https://github.com/Tushaarkolipakula/LeRobot.git so101-guide
bash ~/so101-guide/scripts/setup_wsl.sh
```
It asks for your Ubuntu password. When it says *Done*, **close and reopen Ubuntu**, then attach the USB devices again if needed (A2).

<details>
<summary>What the script does (or do it by hand)</summary>

```bash
sudo apt update && sudo apt install -y build-essential git curl rsync openssh-client   # one dependency is compiled
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc     # uv: fast venv manager
mkdir -p ~/so101_control && cd ~/so101_control
uv venv .venv --python 3.10 && source .venv/bin/activate
uv pip install --torch-backend cpu "lerobot[feetech]==0.4.4"      # no GPU needed on the laptop
sudo usermod -aG dialout,video $USER      # serial port + cameras; then close and reopen Ubuntu
```
The laptop uses **LeRobot 0.4.4**; the GPU server uses **0.7.0** (newer π0.5 code). They only talk through
the panel's own HTTP API, so the versions don't clash.
</details>

Find the arm's port: `source ~/so101_control/.venv/bin/activate && lerobot-find-port` (unplug the USB when asked). Usually **`/dev/ttyACM0`**.
*Permission denied?* You haven't reopened Ubuntu since `usermod`; quick fix: `sudo chmod 666 /dev/ttyACM0`.

**Brand-new kit only:** write the motor IDs once: `lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0`.

### A4. Calibration

Calibration tells LeRobot where each joint's middle and ends are. It lives in a file **and** in the motors'
memory, so every laptop driving the same arm must use the **same** file.

- **Our lab arm:** install the shared file, never recalibrate:
  ```bash
  bash ~/so101-guide/scripts/install_calibration.sh
  ```
  Use the ID **`tushaar_so101_follower`** (the panel's default). If a LeRobot tool asks
  *"Press ENTER to use provided calibration file … or type 'c'"*: press **Enter**, never `c`.
- **Your own arm:** choose an ID (here `my_so101`), save it once so the panel uses it, then calibrate:
  ```bash
  echo 'export SO101_ARM_ID=my_so101' >> ~/.bashrc && source ~/.bashrc
  source ~/so101_control/.venv/bin/activate
  lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=$SO101_ARM_ID
  ```
  Hold every joint in the middle of its range → Enter, then move each one through its full range → Enter.
  Do **not** run `install_calibration.sh`: those numbers belong to our arm.

### A5. Health check (the arm never moves)

```bash
cd ~/so101-guide && ~/so101_control/.venv/bin/python scripts/probe_arm.py
```
Expect `calibrated: True`, six joint angles, room-temperature motors and ~12 V each.
*Missing motor IDs 1–4?* The 12 V power is off.

---

## B. Drive the arm with the panel

**Try it with no arm first:**
```bash
cd ~/so101-guide/manual_control && ~/so101_control/.venv/bin/python control_panel.py --sim
```
Open **<http://localhost:8765>** in Windows. Ctrl+C stops it.

**The real arm:**
```bash
cd ~/so101-guide/manual_control && ~/so101_control/.venv/bin/python control_panel.py
```
It finds the cameras itself (`cameras: wrist = /dev/video0, front = /dev/video2`) and opens the tunnel to the
GPU server if you have one (part C). Wrist and front swapped, or another port? Say so:
`control_panel.py --camera wrist=/dev/video2 --camera front=/dev/video0 --port /dev/ttyACM1`. Then:

1. Arm resting, area clear → **Connect**. Nothing moves; the current pose is saved as **rest**.
2. Move a joint by hand: its green **Actual** marker follows.
3. Speed ~15°/s → **Hold all**. The arm holds still, motors on.
4. Click an empty part of the page and drive with the keys. Wrong direction? Tick **invert** on that card.
5. Done → **Park** (drives to rest, then goes limp) → Disconnect → Ctrl+C.

| Joint | Keys | Gamepad |
|---|---|---|
| Base pan | Q / A | left stick ↔ |
| Shoulder | W / S | left stick ↕ |
| Elbow | E / D | right stick ↕ |
| Wrist flex | R / F | D-pad ↕ |
| Wrist roll | T / G | right stick ↔ |
| Gripper | Y / H | RT open / LT close |
| Faster | hold Shift | hold RB |
| **STOP** | **Space / Esc** | **B** |

<details>
<summary><b>Every button, explained</b></summary>

The arm is either **Limp** (motors off, floppy) or **Holding** (motors on, follows your commands).

| Control | What it does |
|---|---|
| **Connect / Disconnect** | Opens or closes the USB link. Never moves the arm. |
| **Hold all** | All motors on, **in place**: nothing jumps. |
| **Go limp** | All motors off. **The arm drops**: only with a hand under it. |
| **Park** | Drives slowly to `rest`, then goes limp. The normal way to finish. |
| **STOP** | Stops all motion and keeps holding. Also stops Park, replay and the Autopilot. |
| **Speed** | Top speed for keys, sliders, poses and replay (2–90°/s). |
| **Actual / Goal** | Green marker: where the joint is (read 50×/s). Blue slider: where you send it. |
| **Strength** | Max force for that motor. The gripper is capped at 50%. |
| **Poses** | Save the pose by name, go back to it later. `rest` is used by Park, `record_start` by demos and the Autopilot. |
| **Teach & replay** | Record a motion, play it back (loop, 0.5×–2×). |
| **? Help** | All of this, inside the panel. |

</details>

<details>
<summary><b>🛡️ Safety built in</b> (enforced in Python, not just the browser)</summary>

- **Limits:** every goal is clamped 2° inside the calibrated range.
- **Speed cap:** joints ramp at the set speed, never jump. The Autopilot has its own cap (default 50°/s).
- **Holding is always in place:** torque on = goal set to the current position first.
- **Dead-man:** page closed or frozen for 1 s → the arm stops and holds.
- **Blocked joint:** a goal can't run more than 25° ahead of the real position; >90% load for 1 s = stopped.
- **Gripper:** 50% torque cap. Park still finishes if the gripper's overload protection has tripped.
- **Autopilot:** refuses to start away from the start pose, stops on any instant jump over 25° and after the time limit.
- **Temperature** warnings at 55 °C / 65 °C (smoothed: this bus sometimes reports bogus spikes).
- **Ctrl+C** leaves the arm holding its pose instead of dropping it.

Only one program can use the arm's port: close the panel before `lerobot-calibrate` or other LeRobot tools.
</details>

---

## C. Set up the GPU server

You need a Linux machine with an NVIDIA GPU that you can SSH into: **16 GB or more** (training needs 12.5 GB free,
running a model about 10 GB), ~16 GB of RAM and ~40 GB of free disk. We tested on an RTX 3090 Ti (24 GB).

**1. SSH key from the laptop** (in Ubuntu):
```bash
ssh-keygen -t ed25519 -f ~/.ssh/so101_gpu -C "so101-laptop"
ssh-copy-id -i ~/.ssh/so101_gpu.pub <server-user>@<server-ip>      # asks for your server password once
nano ~/.ssh/config                                                  # paste the block below, then Ctrl+O, Enter, Ctrl+X
```
When `ssh-keygen` asks for a passphrase, press **Enter** twice (none): the panel connects by itself and cannot type one.
The block gives the server the name the panel looks for:
```
Host so101-gpu
    HostName <server-ip>
    User <server-user>
    IdentityFile ~/.ssh/so101_gpu
    IdentitiesOnly yes
```
Test: `ssh so101-gpu nvidia-smi` (the first time, answer `yes`). *(Another name? Start the panel with `--tunnel-host <name>` and set `SO101_SERVER=<name>`.)*

**2. One setup script on the server** (`ssh so101-gpu` first; it installs the LeRobot 0.7.0 env, the starting π0.5 model, the policy server in tmux):
```bash
git clone https://github.com/Tushaarkolipakula/LeRobot && cd LeRobot/policy_server
SO101_HOME=~/so101_system bash setup_server.sh     # or any folder with 40 GB free
```
At the end it prints one line starting with `echo 'export SO101_REMOTE=…`. Run that line **on the laptop** (in Ubuntu) and
open a new Ubuntu window: it tells the panel where everything is on the server. After a server reboot, run the script again.

**3. Check:** restart the panel. The Autopilot card says **● ready · model …**. That first model is Siddharth's
box→tray one, made for **our** arm: on another arm use it only as the starting point for training, not to drive the arm.

Details, GPU memory notes and the alternative LeRobot async-inference route: [docs/GPU_SERVER.md](docs/GPU_SERVER.md).

---

## D. Teach it a task: record demos

> 🧠 **The idea:** π0.5 is a vision-language-action model. It already "knows" a lot about seeing and moving.
> You show it **your** task on **your** arm 30–50 times, and it learns to copy you from what the cameras see.

**Once: the start pose.** Every demo and every Autopilot run starts from the same pose, with the wrist camera
looking at the work area. Put the arm there and press **Save as start pose** (Record demos card).

<p align="center"><img src="docs/img/wrist_view.jpg" width="420" alt="Wrist camera view at the start pose: black box ahead, pink tray to the right"><br>
<sub>What the wrist camera sees at our start pose. Set up the scene the same way for every demo and every run.</sub></p>

**Each demo** (Record demos card):

1. **Dataset:** a short name, e.g. `black_box2`. **Task:** the sentence, e.g. `pick up the black box`.
   Use **exactly** the same sentence every time (pick it from the suggestions).
2. **⤢ Go to start pose**, set up the objects, **hold the arm**.
3. **● Start episode**: the arm goes limp. Do the task by hand, smoothly. Keep your hand **behind the wrist**, out of the cameras.
4. **✓ Save** (or ✕ Discard). The log shows the images from each camera: `wrist 120, front 230 images`.
5. Move the objects a little, repeat. **30–50 demos per task.**

**Many tasks, one model:** put 5 objects on the table, give each its own sentence
(`pick up the red cup`, `pick up the blue marker`, …), and record them **mixed** (task 1, 2, 3, … 1, 2, 3).
Keep **all** objects on the table in every demo, so the model has to read your sentence to choose. Record **every
sentence in each layout** before you move the objects: if a layout only ever goes with one sentence, the model learns the
layout and ignores what you type.

**What we recorded for our five-object model:** 58 layouts × 5 sentences = 290 demos (55 min) with both cameras, then
*Train* with the **12 hours** quality.

<details>
<summary>What gets saved</summary>

`recordings/<dataset>/episode_000012/` holds `episode.json` (joints at 30 fps, actions, task, cameras, calibration)
and the JPEGs: `000123.jpg` (wrist), `front_000123.jpg` (front). For a hand-guided demo, the action is where the arm
is 2 frames later, the way a leader arm would have commanded it. The trainer turns all of this into a
**LeRobot v3.0 dataset** with `observation.state`, `action`, `observation.images.wrist`, `observation.images.front`.
</details>

---

## E. Train a model

In the panel's **Train on GPU** card: tick the dataset(s), check the model name (`v2`), choose the *Quality*
(**12 hours**, or **Best** if you have the time) and leave *Start from* on **Automatic** → **⇪ Send to GPU & train** → confirm.

```mermaid
sequenceDiagram
    participant P as 💻 Panel
    participant S as 🖥️ GPU server
    P->>S: rsync recordings
    P->>S: start so101_train.py in tmux
    Note over P: training on the GPU server, close the laptop now
    S->>S: build LeRobot dataset (both cameras)
    S->>S: pause the policy server, wait for GPU memory
    S->>S: fine-tune π0.5 with LoRA (every demo seen 4 times)
    S->>S: test the last 4 checkpoints on demos it never saw, keep the best
    S->>S: register model, restart the policy server with it
    P-->>S: every 30 s, read progress (step 8400 of 50000, 25 h left)
    Note over P,S: finished, v2 is loaded and ready in the Autopilot card
```

The time depends on your demos; the card shows an estimate. With two cameras on our shared RTX 3090 Ti:

| Quality | 100 demos | 250 demos |
|---|---|---|
| 12 hours (every new demo ~twice, plus some it already knows) | 12 h | 12 h |
| Best (4 passes) | ~12 h | ~30 h |
| Faster (2 passes) | ~6 h | ~15 h |

The panel shows the progress when you reopen it. The same thing from a terminal:
`bash train_on_server.sh v2 --no-siddharth --only black_box2` (in `manual_control/`).

<details>
<summary>Under the hood</summary>

- **LoRA** (rank 32) on π0.5's action expert and the language model's attention: fits next to other GPU jobs
  (hard memory cap 12.25 GB, batch 6, auto-retry at batch 4 if memory runs out). If it is killed halfway, it carries on
  from its last checkpoint.
- **Starts from your newest model** that uses the same cameras and knows one of the tasks; the first time, from a π0.5
  model already fine-tuned on SO-101 box→tray demos.
- **Varied on purpose**, so it learns the objects and not the photos: light and colour on both cameras, a small crop and
  tilt of the front view, and 3 of 10 frames get the task in other words (*grab the tape*).
- **Cleans the demos:** repairs glitched joint readings and cuts long pauses.
- **Tests itself:** 5% of the demos of each task are never trained on. `so101_test.py` scores the last checkpoints on them
  (how close to the demo's path and grasp, and whether the right sentence wins). The best one is loaded, and if the model
  it started from still scores better, that one stays the default.
- **New camera, same weights:** lerobot-train keeps the starting model's camera list, which would silently ignore the
  front camera. `so101_train.py` starts from a copy of the model whose config lists both cameras.
- Demos without every camera (older wrist-only ones) are skipped: keep two-camera demos in their own dataset.
- Stats are recomputed from your dataset, so models trained here use **your** calibration and need no offsets.
</details>

---

## F. Autopilot

1. **Autopilot** card: the new model is already loaded after training (*model v2 · cameras: wrist + front*).
   For an older one: pick it → **Load** (~2 min).
2. **Task:** one of the model's sentences (the box suggests them).
3. **⤢ Go to start pose** → it says *✓ at the start pose*. Put the objects where they were in your demos.
4. **2 · Dry run**: the model plans, the arm doesn't move. *first step jump* should be small.
5. Hand near **Space** → **3 · ▶ Start autopilot**.

| Setting | Default | Why |
|---|---|---|
| **speed °/s** | 50 | Hand-guided demos move at 40–70°/s. Too slow and the arm lags behind what the model expects. |
| **grip lead** | 15 steps (0.5 s) | Opens the gripper earlier than planned, so the fingers are open before they reach the object. Closing stays on time. |
| **steps/chunk** | 20 | How many of the model's 50 planned steps run before it looks again (20 = 0.67 s). |
| **limit s** | 60 | The run stops by itself after this. |

---

## 💡 What we learned the hard way

| Symptom | Real cause | Fix (now built in) |
|---|---|---|
| Arm wanders off to one side | It wasn't at the start pose, so the camera saw a view it never trained on | Autopilot refuses to start more than 6° from the start pose |
| Moves in slow motion, overshoots, gets lost | Demos were played back at the 25°/s jog speed, half the demo speed | Separate Autopilot speed cap (50°/s) |
| Reaches the object, knocks it away | The gripper opened too late | **grip lead** opens it 0.5 s early |
| Box placed differently → fails | The model only knows the scenes in your demos | Record with objects in slightly different spots; set the scene like the demos |
| Someone else's model almost works | Different calibration of the same arm | Camera-measured offsets ([docs/AUTOPILOT.md](docs/AUTOPILOT.md)), or just record your own demos |
| Goes to the wrong object | Every layout was recorded with one sentence, so the model learned the layout, not the words | Record **every sentence in each layout** (this is the main change behind 31% → 63%) |
| Front camera silently ignored | lerobot-train keeps the starting model's camera list | Trainer rewrites the starting config |
| Gripper stuck, Park never finishes | Gripper overload protection tripped on an object | Park finishes anyway; power-cycle to reset the motor |

---

## 📊 Our results

Five objects on the table, one sentence each. *Does the arm head for the object you name?* Tested on recordings of 2 table
layouts that neither model trained on, 250 predictions per model. Pure guessing scores 20%.

| | model_5b | model_6 |
|---|---|---|
| **Goes to the named object** | 31% | **63%** |
| Same, in other words (*grab the …*) | 43% | **59%** |
| Distance to the human path, per joint | 3.6° | **3.0°** |
| Distance to the human grasp, per joint | 2.8° | **2.4°** |

Tape 84%, juice box 78%, red box 56%, black box 50%, blue box 48%. The main change for model_6: it also learned from layouts
recorded with **all five sentences**. (It also had more demos and varied pictures, so not all of the gain has to come from that.)
**These are not success rates on the real arm:** those are not counted yet.

Run the same test on your own model, with whole layouts it never trained on (on the server; load the model first):
```bash
export SO101_HOME=~/so101_system && cd $SO101_HOME
env/bin/python so101_test.py --http --same-scene --episodes 5_objects/episode_000{260..264}
```

---

## 🤗 Our demos and models

Everything is public on Hugging Face.

| Dataset | What |
|---|---|
| [**so101_5_objects**](https://huggingface.co/datasets/GleefulWash/so101_5_objects) | 290 demos, 5 objects, 5 sentences, wrist + front camera |
| [**so101_black_box**](https://huggingface.co/datasets/GleefulWash/so101_black_box) | 70 demos of *pick up the black box*, wrist camera |

| Model (π0.5) | What |
|---|---|
| [**pi05_so101_model_6**](https://huggingface.co/GleefulWash/pi05_so101_model_6) | **newest and best:** 5 objects, trained with mixed layouts |
| [pi05_so101_model_5b](https://huggingface.co/GleefulWash/pi05_so101_model_5b) | 5 objects, after cleaning the demos |
| [pi05_so101_model_5](https://huggingface.co/GleefulWash/pi05_so101_model_5) | 5 objects, first version |
| [pi05_so101_black_box_v1](https://huggingface.co/GleefulWash/pi05_so101_black_box_v1) | one task, wrist camera only |

> ⚠️ These models know **our** arm, calibration, cameras and table. On another arm, use them as a starting point for training,
> not to drive it.

---

## 📁 Repository layout

```
manual_control/                 💻 laptop (WSL, LeRobot 0.4.4)
  control_panel.py              the panel: 50 Hz safe control loop, web server, recorder, Autopilot, trainer
  index.html                    the dashboard
  train_on_server.sh            upload demos + start training on the GPU (the panel's Train button runs it)
  measure_offsets.sh, capture_samples.py, autopilot_reference.jpg   camera-based offset measurement
policy_server/                  🖥️ GPU server (LeRobot 0.7.0)
  policy_server.py              HTTP policy server: /info /models /load /act (port 8770, multi-camera)
  so101_train.py                recordings → LeRobot dataset → π0.5 LoRA → registry
  so101_test.py                 scores models on demos they never trained on, picks the best checkpoint; same-scene sentence test
  capped_train.py               lerobot-train with a GPU memory cap + picture and sentence variation
  setup_server.sh               one-time setup of a new server
  pose_regressor.py             camera pose reader for measure_offsets.sh
  registry.example.json         list of loadable models
scripts/                        setup_wsl.sh · install_calibration.sh · probe_arm.py · list_camera_formats.py · run_robot_client.py
calibration/                    the lab arm's shared calibration + its Autopilot offsets (install_calibration.sh installs both)
docs/
  AUTOPILOT.md                  Autopilot, recording and training in depth (offsets, cameras, settings)
  GPU_SERVER.md                 SSH, server environment, GPU memory, async-inference alternative
  TROUBLESHOOTING.md            every problem we hit and its fix
```

---

<div align="center">

Built on 🤗 [LeRobot](https://github.com/huggingface/lerobot) and [π0.5](https://www.physicalintelligence.company/blog/pi05) ·
starting model and box→tray demos by [Siddharth Maramreddy](https://huggingface.co/SiddharthMaramreddy)

**Show it 50 times. Then let it go. 🦾**

</div>
