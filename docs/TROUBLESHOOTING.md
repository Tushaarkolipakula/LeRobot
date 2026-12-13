# Troubleshooting

Every problem below actually happened during this setup, or is a common trap.

## Installation

**`Failed to build evdev` (or `gcc: not found`) while installing LeRobot**
Ubuntu has no compiler yet: `sudo apt update && sudo apt install -y build-essential`, then run `setup_wsl.sh` again.

## USB / ports

**`ls /dev/ttyACM*` shows nothing in Ubuntu**
The device isn't attached to WSL. In PowerShell run `usbipd list`: its state should say
`Attached`. If it says `Shared` or `Not shared`, run (as Administrator)
`usbipd bind --busid <BUSID>` once, then `usbipd attach --wsl --auto-attach --busid <BUSID>`.
After a reboot or replug you need the `attach` command again, unless an `--auto-attach` window is open.
While attached to WSL, the device disappears from Windows (no `COM3`). That's normal.

**`Permission denied: '/dev/ttyACM0'`**
Your user isn't in the `dialout` group yet: `sudo usermod -aG dialout,video $USER`, then fully close
and reopen Ubuntu (or run `wsl --shutdown` in PowerShell). Quick one-session fix: `sudo chmod 666 /dev/ttyACM0`.

**`Could not connect` / `port is busy`**
Only one program can use the arm's port. Close the panel before `lerobot-calibrate`,
`lerobot-teleoperate` or a robot client, and the other way round. Check with `ps aux | grep -i lerobot`.

**The port changed to `/dev/ttyACM1`**
This happens after replugging while the old port is still held. Close everything, then run `lerobot-find-port` again.

## Calibration

**Calibration mismatch on connect**
The panel writes your saved calibration file to the motors (what LeRobot does when you press ENTER)
only if the arm is limp. If the arm is holding (torque on) and the calibration differs, it refuses.
Support the arm, power-cycle it, then connect again.

**Someone recalibrated the lab arm from their own laptop**
The motors now hold their numbers, not the shared ones. With the arm limp, connecting the panel (with the shared
file installed) writes the shared values back. Nothing moves. To stop this from recurring, everyone should
install the same file (`bash scripts/install_calibration.sh`) and nobody should run `lerobot-calibrate` on the lab arm.
If the arm genuinely needed a new calibration, commit the new file to `calibration/` and have everyone re-run
`bash scripts/install_calibration.sh --force`.

**`No calibration file found for id ...`**
The `--id` must be exactly the one used with `lerobot-calibrate`. List yours:
`ls ~/.cache/huggingface/lerobot/calibration/robots/so_follower/`

## Camera

**The camera image is mostly GREEN, with a grey strip at the top**
The camera was sending raw YUYV video, which is too heavy for WSL's USB link (usbipd), so most of each
frame is lost. The panel asks for **MJPG** (compressed), which fixes it. Check the formats with
`python3 scripts/list_camera_formats.py`. For LeRobot's own tools, add `fourcc: MJPG` to the camera config.

**No camera found / black image**
- Is it attached with usbipd (README A2)? `ls /dev/video*`
- One USB camera usually creates **two** nodes, `/dev/video0` (picture) and `/dev/video1` (metadata only).
  Use the one that `list_camera_formats.py` marks as `capture`.
- A completely black image is often the **lens cover** still on.
- If `/dev/video*` never appears, your WSL kernel lacks USB camera (UVC) support: update WSL (`wsl --update`).

## Control panel

**The browser can't open `http://localhost:8765`**
Is the panel running in Ubuntu, and did it print the "open http://localhost:8765" line? WSL normally
forwards `localhost` to Windows. If it doesn't, run `hostname -I` in Ubuntu and open `http://<that-ip>:8765`
after starting the panel with `--host 0.0.0.0`. Be careful: that lets any device on your network that can
reach the laptop drive the arm, so only do it on a network you trust.

**Keys do nothing**
Click an empty part of the page first, so it has keyboard focus. Typing in a text box doesn't drive the arm.
Joints only move while **Holding**: press Hold all.

**A joint moves the opposite way to what I expect**
Tick **invert** on that joint's card. It's saved in your browser.

**"Motion frozen: motor too hot", but the motor is cool**
That happened in an earlier version. This bus sometimes returns false temperature readings
(we saw 39 → 71 → 39 °C within 0.1 s), and each one triggered a freeze. Current version: temperature only
warns, and readings are median-filtered. Feel the motor: if you can't keep a finger on it, that's real
heat, so Park and let it cool. The shoulder motor warms up most, because it holds the arm up against gravity.

**The arm stops by itself while moving**
- You let go of the key, or the page lost focus (keys release), or
- the **dead-man** stop fired because the page stopped responding for 1 s (a closed tab or a frozen browser), or
- the **stall guard** fired: the joint pushed at more than 90% load for 1 s (blocked, or holding something heavy).
  The events list says which.

**Ctrl+C and the arm is still stiff**
That's on purpose: it keeps holding so it doesn't fall. Restart the panel and click **Park**. Or support
the arm and click **Go limp**.

## GPU server

**`No space left on device`**
pi0.5 weights are about 14 GB. Check with `df -h ~`. Clear old checkpoints, datasets or `~/.cache/uv`.

**CUDA out of memory**
Another job may share the GPU (`nvidia-smi`): wait for it. Running a model needs about 10 GB free, training 12.5 GB,
so use a card with 16 GB or more. (Alternative route only: run the policy in bfloat16, see GPU_SERVER.md.)

**Client error `invalid choice: 'so101_follower'`**
Use `scripts/run_robot_client.py` (it registers the SO-101 robot types) rather than LeRobot's built-in client entry point.
