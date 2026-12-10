# SO-101 arm: full laptop control without a leader arm

This is a step-by-step guide plus the code for driving a **LeRobot SO-101 follower arm**
from a laptop browser: all 6 joints, torque, strength, poses, teach & replay, and a live
camera view, with keyboard or gamepad. **No leader arm needed.**
It also covers connecting a remote **GPU server** that runs a pi0.5 policy.

It starts from nothing: a Windows laptop and an assembled arm. Follow the steps in order.

```
 Laptop (Windows 11)                                    Optional: GPU server
 ┌──────────────────────────────────────────────┐      ┌──────────────────────┐
 │ Browser  ── http://localhost:8765 ──┐        │      │ LeRobot policy server│
 │                                     ▼        │ SSH  │ pi0.5 weights        │
 │ WSL Ubuntu: control_panel.py ── USB ──► SO-101│◄────►│ (see docs/)          │
 │            (LeRobot 0.4.4)   └ USB ──► camera│      └──────────────────────┘
 └──────────────────────────────────────────────┘
```

> **Status.** The laptop control panel has been used on a real SO-101 (calibration, connect,
> torque, keyboard driving, poses, Park). The pi0.5-on-GPU part is documented but **not yet
> run end-to-end**: see [docs/GPU_SERVER.md](docs/GPU_SERVER.md).

---

## Contents
1. [What you need](#1-what-you-need)
2. [Install WSL (Ubuntu) on Windows](#2-install-wsl-ubuntu-on-windows)
3. [Give WSL the arm and camera over USB](#3-give-wsl-the-arm-and-camera-over-usb)
4. [Install LeRobot 0.4.4](#4-install-lerobot-044)
5. [Find the arm's port](#5-find-the-arms-port)
6. [New kit only: set the motor IDs](#6-new-kit-only-set-the-motor-ids)
7. [Calibration (lab arm: use the shared file)](#7-calibration)
8. [Check the arm without moving it](#8-check-the-arm-without-moving-it)
9. [Run the control panel](#9-run-the-control-panel)
10. [Using the panel](#10-using-the-panel)
11. [Safety built in](#11-safety-built-in)
12. [Autopilot: type a task, the arm does it](#12-autopilot-type-a-task-the-arm-does-it)
13. [Repository layout](#13-repository-layout)

Problems? See **[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)**.

---

## 1. What you need

**Hardware**
- An assembled **SO-101 follower arm** with its Feetech STS3215 motors and controller board.
  Assembly guide: <https://huggingface.co/docs/lerobot/so101>
- The arm's **power supply** (about 12 V) and a **USB data cable** to the laptop.
- Optional: a **USB camera**, for example a wrist camera. It may come with a black protective
  cover: **remove it** before use.
- Optional: a **gamepad** (Xbox-style) for game-like control.

**Software**
- Windows 10/11 with **WSL 2**. Everything robot-related runs inside Ubuntu (WSL).
  Native Ubuntu works too: skip steps 2 and 3.
- A web browser (Chrome or Edge recommended for gamepad support).

> **Safety first, every session:** clear space around the arm, keep a hand near the power
> switch, and start slow. Unplugging the power is always the hard stop.

---

## 2. Install WSL (Ubuntu) on Windows

In **PowerShell as Administrator**:

```powershell
wsl --install -d Ubuntu
```

Reboot if asked, open **Ubuntu** from the Start menu, and create a Linux username and password.
From now on, **"in Ubuntu"** means in that terminal.

---

## 3. Give WSL the arm and camera over USB

WSL can't see USB devices until you share them with **usbipd-win**.

1. Install usbipd-win (PowerShell as Administrator):
   ```powershell
   winget install --interactive --exact dorssel.usbipd-win
   ```
2. Plug in the arm's USB cable (and the camera), then list devices:
   ```powershell
   usbipd list
   ```
   The arm board shows up as something like `USB-Enhanced-SERIAL CH343 (COM3)`, and a camera
   as `USB2.0_CAM1` or similar. Note each device's **BUSID** (for example `1-1`).
3. Share each one (once per device, as Administrator), then attach it to WSL:
   ```powershell
   usbipd bind --busid 1-1
   usbipd attach --wsl --auto-attach --busid 1-1
   ```
   Keep the `--auto-attach` window open: it re-attaches the device if you unplug and
   replug it. Use a second window for the camera's BUSID.

Check in Ubuntu:
```bash
ls /dev/ttyACM* /dev/video*
```
You should see `/dev/ttyACM0` (the arm) and `/dev/video0` (the camera).

---

## 4. Install LeRobot 0.4.4

In Ubuntu:

```bash
# uv: a fast Python package/venv manager
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# a folder and virtual environment for the robot
mkdir -p ~/so101_control && cd ~/so101_control
uv venv .venv --python 3.10
source .venv/bin/activate
uv pip install "lerobot[feetech]==0.4.4"

# let your user open the arm's serial port (log out of Ubuntu and back in afterwards)
sudo usermod -aG dialout,video $USER

# get this repository (all later steps use it)
cd ~ && git clone https://github.com/Tushaarkolipakula/LeRobot.git so101-guide
```

Use **LeRobot 0.4.4** everywhere, including the GPU server later. Other versions changed
names and file formats.

Or, after cloning, run the helper script, which does the same: `bash ~/so101-guide/scripts/setup_wsl.sh`.

---

## 5. Find the arm's port

```bash
cd ~/so101_control && source .venv/bin/activate
lerobot-find-port
```
When asked, unplug the arm's USB cable and press Enter. It prints the port, usually
**`/dev/ttyACM0`**. Plug it back in.

If you get `Permission denied` on the port, you haven't logged out and back in since the
`usermod` above. As a quick fix for this session: `sudo chmod 666 /dev/ttyACM0`.

---

## 6. New kit only: set the motor IDs

**Skip this for the lab arm**: its motors are already set up.
Skip it too if the motors were already set up (for example, a pre-assembled arm).
For a brand-new kit, each motor needs its ID (1 to 6) written once, connecting one motor at a time
as the tool asks:

```bash
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
```
Details: <https://huggingface.co/docs/lerobot/so101>

---

## 7. Calibration

Calibration tells LeRobot where the middle and the two ends of each joint's range are. The numbers are
stored in two places: a file on the laptop, and the motors' own memory. Every laptop that drives
the same arm must use the **same** file, or each laptop overwrites the motors with its own numbers,
and poses or recordings from one laptop won't line up on another.

### 7A. Using our lab arm: install the shared calibration (do NOT recalibrate)

This repository ships the lab arm's calibration:
[calibration/tushaar_so101_follower.json](calibration/tushaar_so101_follower.json).
Install it with:

```bash
bash ~/so101-guide/scripts/install_calibration.sh
```

It copies the file to `~/.cache/huggingface/lerobot/calibration/robots/so_follower/tushaar_so101_follower.json`.
If a *different* file is already there, it stops. Re-run with `--force` to replace it: the old one is backed up.

Then use the ID **`tushaar_so101_follower`** in every command (`--id` / `--robot.id`).

- **Do not run `lerobot-calibrate` on the lab arm.** If some LeRobot tool asks
  *"Press ENTER to use provided calibration file … or type 'c'"*, just press **Enter**.
  Never type `c`: that starts a new calibration and changes the values.
- If the arm really must be recalibrated (a motor replaced, a joint reassembled), do it once, then
  commit the new file to `calibration/` so everyone gets it.

### 7B. Your own (different) arm: calibrate it yourself

Skip this for the lab arm. Choose an ID for your arm and reuse it everywhere instead of
`tushaar_so101_follower`:

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=<your_arm_id>
```
1. Move the arm by hand to the **middle** of its range and press Enter.
2. Move **every joint through its full range** (not the wrist roll) and press Enter.

The result is saved to `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<your_arm_id>.json`.
Every arm's numbers differ, so never use the lab arm's file for a different arm.

---

## 8. Check the arm without moving it

Run the **read-only** probe. It writes nothing and never turns torque on.

```bash
cd ~/so101-guide
~/so101_control/.venv/bin/python scripts/probe_arm.py --port /dev/ttyACM0 --id tushaar_so101_follower
```
With the shared calibration installed, `calibrated: True` means the motors hold exactly the
lab file's values.

Expected: `calibrated: True`, six joint positions in degrees, temperatures around room
temperature, and about 12 V on every motor. To see the camera formats:
`python3 scripts/list_camera_formats.py`

---

## 9. Run the control panel

**First, practise in simulation.** This needs no arm at all:

```bash
cd ~/so101-guide/manual_control
~/so101_control/.venv/bin/python control_panel.py --sim
```
Open **<http://localhost:8765>** in your Windows browser. (WSL forwards `localhost`.)
Press Ctrl+C in Ubuntu to stop.

**Then, the real arm:**
1. Let the arm rest in a folded, stable pose. Remove the camera cover. Clear the area.
2. Start the panel. Its defaults are `/dev/ttyACM0` and the lab arm's ID, so for the lab arm no options are needed.
   For your own arm, add `--id <your_arm_id>`.
   ```bash
   cd ~/so101-guide/manual_control
   ~/so101_control/.venv/bin/python control_panel.py
   ```
   The camera is picked up automatically if `/dev/video0` exists. Otherwise use
   `--camera wrist=1`, or `--no-camera`.
3. Open <http://localhost:8765> and click **Connect**. The arm does **not** move, and its
   current pose is saved as **rest** (used by Park).
4. Move the arm gently by hand: the green **Actual** markers should follow.
5. Set **Speed** to about 15°/s and click **Hold all**. The arm should simply hold still.
6. Click an empty part of the page and drive with the keys. If a joint moves the wrong way,
   tick **invert** on its card.
7. When you're done, click **Park**. Then Disconnect, then Ctrl+C.

---

## 10. Using the panel

The arm is always in one of two states:
- **Limp** (motors off): floppy, you can move it by hand.
- **Holding** (motors on): it holds its position and follows your commands.

| Control | What it does |
|---|---|
| **Connect / Disconnect** | Opens or closes the USB link. Never moves the arm. Disconnecting leaves the motors as they are. |
| **Hold all** | All motors on, **in place**. Nothing jumps. |
| **Go limp** | All motors off. **The arm drops**: only use it with a hand under the arm. |
| **Park** | The normal way to finish: drives slowly to the saved `rest` pose, then goes limp. |
| **STOP** (Space / Esc / gamepad B) | Stops all motion and keeps holding, so nothing drops. Cancels Park and replay. |
| **Speed** | Top speed for every joint, whatever is moving it (2–90°/s). |
| **Actual** (green marker) | Where the joint really is (read 50×/s). |
| **Goal** (blue slider, −/+) | Where you are sending it. The joint drives there at the set speed. |
| **Strength** | The most force that motor may use. Lower it for a gentler arm. Gripper is capped at 50%. |
| **Holding / Limp switch** | One motor on or off. Example: make only the wrist limp, pose it by hand. |
| **Poses** | Save the current pose by name and go back to it later. A pose named `rest` is what Park uses. |
| **Teach & replay** | **Record**, move the arm (by hand while limp, or with keys), **Stop & save**, then **Play** (loop, 0.5×–2×). |
| **? Help** | All of the above, inside the panel. |

**Keys and gamepad**

| Joint | Keys | Gamepad |
|---|---|---|
| Base pan | Q / A | left stick ↔ |
| Shoulder | W / S | left stick ↕ |
| Elbow | E / D | right stick ↕ |
| Wrist flex | R / F | D-pad ↕ |
| Wrist roll | T / G | right stick ↔ |
| Gripper | Y / H | RT open / LT close |
| Faster | hold Shift | hold RB |
| STOP | Space / Esc | B |

Poses and motions are saved next to the panel as `poses.json` and `motions.json`.

---

## 11. Safety built in

All of these are enforced in `control_panel.py`, not only in the browser:

- **Limits:** every goal is clamped 2° inside the calibrated range. (In degree mode, LeRobot 0.4.4 does
  not clamp by itself.)
- **Speed cap:** joints move at most at the set speed (default 25°/s, max 90°/s), never a jump.
- **Holding is always in place:** turning torque on first sets each goal to the current position.
- **Dead-man stop:** if the browser page closes or stops responding for 1 s, the arm stops and holds.
- **Blocked joints:** a goal can't run more than 25° ahead of the real position.
- **Stall guard:** a body joint pushing at more than 90% load for 1 s is stopped where it is.
- **Gripper:** capped at 50% torque, with overload protection, so it can't crush things or burn out.
- **Temperature:** a warning only, at 55 °C (warm) and 65 °C (hot). Readings are smoothed because this bus
  sometimes reports false values (for example 39 → 71 → 39 °C). The motors keep their own firmware overheat cut-out.
- **USB errors:** after 5 failed reads in a row the arm holds still. Control comes back by itself.
- **Ctrl+C:** the arm keeps holding its pose instead of dropping. Use Park to lay it down.

Only one program can use the arm's port at a time. Close the panel before running
`lerobot-calibrate`, `lerobot-teleoperate` or a policy client.

---

## 12. Autopilot: type a task, the arm does it

The panel's **Autopilot** card runs a **pi0.5** policy on the GPU server. You type a sentence such as
`put the box in the pink tray` and press Start, and the arm does the task from what the wrist camera sees.
**Record demos** and `train_on_server.sh` teach it your own tasks:
record 30–50 demos per task in the panel, run one command, then pick the new model in the card.

Full guide: **[docs/AUTOPILOT.md](docs/AUTOPILOT.md)**. It covers running the box → tray model, measuring
calibration offsets with the camera, recording, training, and troubleshooting.
Low-level remote-GPU notes (SSH key, tunnel, GPU memory): [docs/GPU_SERVER.md](docs/GPU_SERVER.md).

---

## 13. Repository layout

```
README.md                      this guide
manual_control/
  control_panel.py             the panel: web server + 50 Hz safe control loop + Autopilot + demo recorder
  index.html                   the dashboard page
  autopilot.json               Autopilot settings + the lab arm's calibration offsets for the box->tray model
  autopilot_reference.jpg      start view of the box->tray demos
  measure_offsets.sh           measure those offsets with the camera (arm never moves)
  capture_samples.py           used by measure_offsets.sh
  train_on_server.sh           upload your demos and train a new model on the GPU server
policy_server/                 runs on the GPU server (LeRobot 0.7.0)
  policy_server.py             HTTP policy server the Autopilot talks to (port 8770)
  so101_train.py               recordings -> LeRobot dataset -> pi0.5 LoRA fine-tune -> registry
  capped_train.py              lerobot-train with a GPU memory cap
  pose_regressor.py            camera pose reader for measure_offsets.sh
  setup_server.sh              one-time setup of a new server
  registry.example.json        template for the list of loadable models
scripts/
  setup_wsl.sh                 step 4 in one go (uv, venv, LeRobot, port permissions)
  install_calibration.sh       step 7A: install the lab arm's shared calibration
  probe_arm.py                 read-only health check of the arm
  list_camera_formats.py       which formats each camera supports (MJPG / YUYV)
  run_robot_client.py          LeRobot async robot client wrapper (for a policy server)
docs/
  AUTOPILOT.md                 Autopilot, recording and training guide
  GPU_SERVER.md                remote GPU + pi0.5 setup
  TROUBLESHOOTING.md           fixes for every problem we hit
calibration/
  tushaar_so101_follower.json  the lab arm's shared calibration (install with scripts/install_calibration.sh)
```

Built on [LeRobot](https://github.com/huggingface/lerobot) by Hugging Face.
