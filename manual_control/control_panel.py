#!/usr/bin/env python3
"""
SO-101 laptop control panel (no leader arm needed).

Runs inside WSL next to LeRobot 0.4.4 and serves a web page on http://localhost:8765
that lets you drive all 6 joints with sliders, keyboard or a gamepad, switch torque
per joint, set torque limits, save poses, and watch the camera.

Safety layers (all enforced here on the server, not just in the browser):
  * Every command is clamped to YOUR calibrated range (minus a small margin).
  * Joints move at a capped speed (default 25 deg/s, max 90 deg/s), never a jump.
  * Turning torque on first sets the goal = current position, so nothing jumps.
  * Dead-man: if the browser stops talking for 1 s, the arm stops and holds.
  * The command can never lead the real position by more than 25 deg (blocked joint).
  * A body joint pushing at >90% load for 1 s is stopped where it is (stall guard).
  * Hot motors (>=55 C warn, >=65 C hot) only show a WARNING, nothing is blocked. Readings are
    median-filtered because single garbled reads (e.g. 39 -> 71 -> 39 C) are common on this bus.
    The motors' own firmware over-temperature protection is left untouched.
  * 5 bus errors in a row: the arm holds still; control comes back by itself once reads work again.
  * Gripper torque is capped at 50% (same as LeRobot) so it cannot crush or burn out.
  * Ctrl+C keeps the arm HOLDING its pose (no drop). Use "Park" to lay it down limp.

Usage (inside WSL):
  ~/so101_control/.venv/bin/python control_panel.py --port /dev/ttyACM0 --id tushaar_so101_follower
  ~/so101_control/.venv/bin/python control_panel.py --sim        # no hardware, for practice
"""
import argparse
import json
import logging
import os
import shutil
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HERE = Path(__file__).resolve().parent

LOOP_HZ = 50
DEFAULT_SPEED = 25.0      # deg/s (gripper: %/s)
MAX_SPEED = 90.0
LIMIT_MARGIN = 2.0        # deg kept away from calibrated ends
MAX_FOLLOW_ERR = 25.0     # cmd may not lead the real position by more than this
JOG_TIMEOUT = 0.35        # s: a held key must be refreshed this often
CLIENT_TIMEOUT = 1.0      # s: dead-man for the whole page
TEMP_WARN, TEMP_STOP = 55, 65
STALL_LOAD, STALL_TIME = 90.0, 1.0
TORQUE_CAP = {j: 1000 for j in JOINTS}
TORQUE_CAP["gripper"] = 500

log = logging.getLogger("panel")


# --------------------------------------------------------------------------- hardware
class Hardware:
    """Thin wrapper over LeRobot's FeetechMotorsBus. Only the control thread calls it."""

    def __init__(self, port, robot_id):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True))
        self.bus = self.robot.bus
        if not self.robot.calibration:
            raise RuntimeError(f"No calibration file found for id '{robot_id}'. See README A4 (calibration); for your own arm also set SO101_ARM_ID or pass --id.")

    def limits(self):
        lim = {}
        for j, c in self.robot.calibration.items():
            if j == "gripper":
                lim[j] = (0.0, 100.0)
            else:
                mid = (c.range_min + c.range_max) / 2
                lo = (c.range_min - mid) * 360 / 4095 + LIMIT_MARGIN
                hi = (c.range_max - mid) * 360 / 4095 - LIMIT_MARGIN
                lim[j] = (round(lo, 1), round(hi, 1))
        return lim

    def connect(self):
        """Returns True if the arm was already torqued (left holding by a previous session)."""
        if self.bus.is_connected:  # left open by an earlier attempt that failed halfway
            self.bus.disconnect(disable_torque=False)
        try:
            self.bus.connect()  # opens the port, then pings every motor
            return self._setup()
        except Exception as e:
            if self.bus.is_connected:  # close the port again, so the next Connect starts clean
                try:
                    self.bus.disconnect(disable_torque=False)
                except Exception:  # noqa: BLE001
                    pass
            if "Missing motor IDs" in str(e):
                raise RuntimeError("The motors are not answering. Is the arm's 12 V power plugged in and on? "
                                   "(USB alone powers only the controller board.) Then press Connect again.") from e
            raise

    def _setup(self):
        from lerobot.motors.feetech import OperatingMode

        enabled = self.bus.sync_read("Torque_Enable", normalize=False)
        if any(enabled.values()):
            # Arm is holding a pose. Do NOT disable torque (it would drop). Hold where it is.
            if not self.bus.is_calibrated:
                raise RuntimeError("Arm is torqued but its calibration differs from the file. "
                                   "Support the arm, power-cycle it, then connect again.")
            self.write_goals(self.read_positions())
            self.bus.enable_torque()
            return True
        # Arm is limp (normal after power-on): safe to write settings.
        self.bus.disable_torque()
        if not self.bus.is_calibrated:
            log.info("Writing calibration file to motors (same as pressing ENTER in LeRobot)")
            self.bus.write_calibration(self.robot.calibration)
        self.bus.configure_motors()
        for m in JOINTS:
            self.bus.write("Operating_Mode", m, OperatingMode.POSITION.value)
            self.bus.write("P_Coefficient", m, 16)
            self.bus.write("I_Coefficient", m, 0)
            self.bus.write("D_Coefficient", m, 32)
        self.bus.write("Max_Torque_Limit", "gripper", 500)
        self.bus.write("Protection_Current", "gripper", 250)
        self.bus.write("Overload_Torque", "gripper", 25)
        return False

    def read_positions(self):
        """Joint positions. A glitch on the bus can return nonsense (seen in demos: 2677 deg). A sudden jump is only
        believed when the next read agrees with it; otherwise it counts as a bus error (5 in a row freeze the arm)."""
        def far(a, b):
            return any(abs(a[j] - b[j]) > 15 for j in JOINTS)

        p = self.bus.sync_read("Present_Position")
        last = getattr(self, "_last_pos", None)
        if last is None or far(p, last):
            for _ in range(4):
                q = self.bus.sync_read("Present_Position")
                agree, p = not far(p, q), q
                if agree:
                    break
            else:
                raise RuntimeError("joint readings do not agree with each other")
        if any(abs(p[j]) > 185 for j in JOINTS):
            raise RuntimeError("impossible joint reading")
        self._last_pos = dict(p)
        return p

    def write_goals(self, goals):
        self.bus.sync_write("Goal_Position", goals)

    def telemetry(self):
        t = self.bus.sync_read("Present_Temperature", normalize=False)
        l = self.bus.sync_read("Present_Load", normalize=False)
        v = self.bus.sync_read("Present_Voltage", normalize=False)
        return {j: {"temp": t[j], "load": abs(l[j]) / 10.0, "volt": v[j] / 10.0} for j in JOINTS}

    def torque(self, joints, on):
        (self.bus.enable_torque if on else self.bus.disable_torque)(joints)

    def torque_limit(self, joint, value):
        self.bus.write("Torque_Limit", joint, int(value))

    def disconnect(self):
        self.bus.disconnect(disable_torque=False)


class FakeHardware:
    """Simulated arm so you can practise with the panel without the robot."""

    def __init__(self, *_):
        self.pos = {j: 0.0 for j in JOINTS}
        self.pos.update(shoulder_lift=-95.0, elbow_flex=95.0, wrist_flex=60.0, gripper=5.0)
        self.goal = dict(self.pos)
        self.on = {j: False for j in JOINTS}

    def limits(self):
        return {"shoulder_pan": (-110, 110), "shoulder_lift": (-100, 100), "elbow_flex": (-95, 95),
                "wrist_flex": (-95, 95), "wrist_roll": (-178, 178), "gripper": (0, 100)}

    def connect(self):
        return False

    def read_positions(self):
        for j in JOINTS:
            if self.on[j]:
                self.pos[j] += (self.goal[j] - self.pos[j]) * 0.3
        return dict(self.pos)

    def write_goals(self, goals):
        self.goal.update(goals)

    def telemetry(self):
        return {j: {"temp": 32, "load": min(99.0, abs(self.goal[j] - self.pos[j]) * 4), "volt": 12.1}
                for j in JOINTS}

    def torque(self, joints, on):
        for j in ([joints] if isinstance(joints, str) else joints or JOINTS):
            self.on[j] = on
            self.goal[j] = self.pos[j]

    def torque_limit(self, joint, value):
        pass

    def disconnect(self):
        pass


# --------------------------------------------------------------------------- controller
class Controller:
    def __init__(self, hw, poses_path):
        self.hw = hw
        self.lock = threading.RLock()
        self.poses_path = poses_path
        self.poses = json.loads(poses_path.read_text()) if poses_path.exists() else {}
        self.connected = False
        self.limits = {}
        z = lambda v=0.0: {j: v for j in JOINTS}
        self.present, self.cmd, self.target, self.jog = z(), z(), z(), z()
        self.torque = z(False)
        self.tlimit = {j: TORQUE_CAP[j] for j in JOINTS}
        self.telem = {}
        self.temp_hist = {j: deque(maxlen=5) for j in JOINTS}
        self.temp_level = {j: 0 for j in JOINTS}   # 0 ok, 1 warm, 2 hot (for one-time warnings)
        self.stall_since = z(None)
        self.speed = DEFAULT_SPEED
        self.jog_t = 0.0
        self.client_t = 0.0
        self.parking = False
        self.park_body_t = None     # when the body reached 'rest' during Park
        self.frozen = None          # reason string while motion is frozen
        self.errors = 0
        self.events = deque(maxlen=40)
        self.tick = 0
        self.motions_path = poses_path.with_name(poses_path.stem.replace("poses", "motions") + ".json")
        self.motions = json.loads(self.motions_path.read_text()) if self.motions_path.exists() else {}
        self.recording = None       # list of [t, {joint: pos}] while teaching
        self.rec_t0 = 0.0
        self.play = None            # playback state dict
        self.autopilot = None       # set by main(); halted by every stop path below
        threading.Thread(target=self._loop, daemon=True).start()

    def _halt_autopilot(self, reason):
        if self.autopilot:
            self.autopilot.halt(reason)

    # ---- helpers
    def event(self, msg, level="info"):
        log.info(msg)
        self.events.appendleft({"t": time.strftime("%H:%M:%S"), "msg": msg, "level": level})

    def clamp(self, j, v):
        lo, hi = self.limits.get(j, (-180, 180))
        return max(lo, min(hi, float(v)))

    def hold_all(self):
        self._halt_autopilot("arm told to hold (STOP, key released, safety or page closed)")
        for j in JOINTS:
            self.target[j] = self.cmd[j]
            self.jog[j] = 0.0
        self.parking = False
        if self.play:
            self.play = None
            self.event("Replay stopped", "warn")

    # ---- commands from the page
    def connect(self):
        with self.lock:
            if self.connected:
                return
            already_on = self.hw.connect()
            self.limits = self.hw.limits()
            p = self.hw.read_positions()
            for j in JOINTS:
                self.present[j] = self.cmd[j] = self.target[j] = p[j]
                self.torque[j] = already_on
            self.connected, self.frozen, self.errors = True, None, 0
            if "rest" not in self.poses and not already_on:
                self.poses["rest"] = {j: round(p[j], 1) for j in JOINTS}
                self._save_poses()
                self.event("Saved the current pose as 'rest' (used by Park)")
            self.event("Connected. Arm was already holding: torque ON" if already_on
                       else "Connected. Torque is OFF (arm limp). Press 'Torque ON' to hold.")

    def disconnect(self):
        with self.lock:
            self._halt_autopilot("disconnected")
            if self.connected:
                self.hw.disconnect()
                self.connected = False
                self.event("Disconnected (motors keep their current torque state)")

    def set_torque(self, joint, on):
        with self.lock:
            self._need_conn()
            joints = JOINTS if joint == "all" else [joint]
            if on:
                if self.frozen:
                    raise RuntimeError(f"Motion frozen: {self.frozen}. Clear it first.")
                p = self.hw.read_positions()
                for j in joints:  # goal = where it is now -> no jump
                    self.present[j] = self.cmd[j] = self.target[j] = p[j]
                self.hw.write_goals({j: p[j] for j in joints})
            self.hw.torque(joints, on)
            for j in joints:
                self.torque[j] = on
            if not on:
                self._halt_autopilot("torque turned off")
                self.parking = False
                self.play = None
            self.event(f"Torque {'ON' if on else 'OFF'}: {joint}", "info" if on else "warn")

    def set_jog(self, jog):
        with self.lock:
            if self.frozen:
                return
            for j in JOINTS:
                self.jog[j] = max(-1.0, min(1.0, float(jog.get(j, 0.0))))
            self.jog_t = time.monotonic()
            if any(self.jog.values()):
                self._halt_autopilot("manual control took over")
                self.parking = False
                if self.play:
                    self.play = None
                    self.event("Replay stopped (manual control took over)", "warn")

    def set_targets(self, targets):
        with self.lock:
            self._need_conn()
            if self.frozen:
                raise RuntimeError(f"Motion frozen: {self.frozen}")
            for j, v in targets.items():
                if j in JOINTS and self.torque[j]:
                    self.target[j] = self.clamp(j, v)

    def stop(self):
        with self.lock:
            self.hold_all()
            self.event("STOP: holding current position", "warn")

    def set_speed(self, s):
        with self.lock:
            self.speed = max(1.0, min(MAX_SPEED, float(s)))

    def set_torque_limit(self, joint, value):
        with self.lock:
            self._need_conn()
            v = max(50, min(TORQUE_CAP[joint], int(value)))
            self.hw.torque_limit(joint, v)
            self.tlimit[joint] = v
            self.event(f"Torque limit {joint} = {v / 10:.0f}%")

    def save_pose(self, name):
        with self.lock:
            self._need_conn()
            self.poses[name] = {j: round(self.present[j], 1) for j in JOINTS}
            self._save_poses()
            self.event(f"Pose saved: {name}")

    def go_pose(self, name):
        if name not in self.poses:
            raise RuntimeError(f"No pose named {name}")
        self.set_targets(self.poses[name])
        self.event(f"Moving to pose: {name}")

    def go_start(self):
        """Drive to the saved demo start pose ('record_start') at the speed cap, motors on (holds in place first)."""
        with self.lock:
            self._need_conn()
            if START_POSE not in self.poses:
                raise RuntimeError("No start pose yet: put the arm where demos should start, then 'Save as start pose'")
            if self.frozen:
                raise RuntimeError(f"Motion frozen: {self.frozen}. Clear it first.")
            self._halt_autopilot("going to the start pose")
            self.parking, self.play = False, None
            if not all(self.torque.values()):
                self.set_torque("all", True)  # goal = where it is now -> no jump, then drive slowly
            self.set_targets(self.poses[START_POSE])
            self.event("Moving to the start pose")

    def delete_pose(self, name):
        with self.lock:
            self.poses.pop(name, None)
            self._save_poses()

    def park(self):
        with self.lock:
            if "rest" not in self.poses:
                raise RuntimeError("No 'rest' pose saved")
            self.frozen = None  # Park must always be possible
            self._halt_autopilot("Park pressed")
            self.set_targets(self.poses["rest"])
            self.parking, self.park_body_t = True, None
            self.event("Parking: moving to 'rest', torque turns off when there")

    # ---- teach & replay
    def rec_start(self):
        with self.lock:
            self._need_conn()
            self.recording = []
            self.rec_t0 = time.monotonic()
            self.event("Recording motion: move the arm (by hand if limp, or with keys)")

    def rec_stop(self, name):
        with self.lock:
            frames, self.recording = self.recording, None
            if not frames or len(frames) < 5:
                raise RuntimeError("Recording too short, nothing saved")
            name = (name or "").strip() or time.strftime("motion_%H%M%S")
            self.motions[name] = frames
            self.motions_path.write_text(json.dumps(self.motions))
            self.event(f"Saved motion '{name}' ({frames[-1][0]:.1f} s)")

    def rec_cancel(self):
        with self.lock:
            self.recording = None

    def play_motion(self, name, loop=False, rate=1.0):
        with self.lock:
            self._need_conn()
            if name not in self.motions:
                raise RuntimeError(f"No motion named {name}")
            if self.recording is not None:
                raise RuntimeError("Stop recording first")
            if not all(self.torque.values()):
                self.set_torque("all", True)   # holds where it is: no jump
            self.parking = False
            self.play = {"name": name, "frames": self.motions[name], "phase": "approach",
                         "i": 0, "t0": 0.0, "loop": bool(loop), "rate": max(0.25, min(2.0, float(rate)))}
            self.event(f"Replaying '{name}': moving slowly to its start pose first")

    def delete_motion(self, name):
        with self.lock:
            self.motions.pop(name, None)
            self.motions_path.write_text(json.dumps(self.motions))

    def _replay_step(self, now):
        p = self.play
        frames = p["frames"]
        if p["phase"] == "approach":
            first = frames[0][1]
            for j in JOINTS:
                self.target[j] = self.clamp(j, first[j])
            if all(abs(self.present[j] - self.target[j]) < 3 for j in JOINTS):
                p["phase"], p["t0"], p["i"] = "run", now, 0
            return
        t = (now - p["t0"]) * p["rate"]
        while p["i"] < len(frames) - 1 and frames[p["i"] + 1][0] <= t:
            p["i"] += 1
        if p["i"] >= len(frames) - 1:
            for j in JOINTS:
                self.target[j] = self.clamp(j, frames[-1][1][j])
            if p["loop"]:
                p["phase"] = "approach"
            else:
                self.play = None
                self.event(f"Replay of '{p['name']}' finished")
            return
        (ta, a), (tb, b) = frames[p["i"]], frames[p["i"] + 1]
        k = (t - ta) / max(1e-6, tb - ta)
        for j in JOINTS:
            self.target[j] = self.clamp(j, a[j] + (b[j] - a[j]) * k)

    def clear_freeze(self):
        with self.lock:
            self.frozen, self.errors = None, 0
            self.event("Freeze cleared")

    def touch(self):
        self.client_t = time.monotonic()

    def _need_conn(self):
        if not self.connected:
            raise RuntimeError("Not connected")

    def _save_poses(self):
        self.poses_path.write_text(json.dumps(self.poses, indent=2))

    def _freeze(self, reason):
        if not self.frozen:
            self.frozen = reason
            self.hold_all()
            self.event(f"MOTION FROZEN: {reason}", "error")

    # ---- the 50 Hz control loop
    def _loop(self):
        dt = 1.0 / LOOP_HZ
        jog_was_active = False
        while True:
            t0 = time.monotonic()
            with self.lock:
                if self.connected:
                    try:
                        self._step(dt, t0, jog_was_active)
                        jog_was_active = (t0 - self.jog_t) < JOG_TIMEOUT and any(self.jog.values())
                        self.errors = 0
                        if self.frozen:  # link works again -> give control back (arm is holding still)
                            self.frozen = None
                            self.event("USB link OK again: control restored")
                    except Exception as e:  # noqa: BLE001
                        self.errors += 1
                        log.warning("bus error: %s", e)
                        if self.errors >= 5:
                            self._freeze(f"5 bus errors in a row ({e})")
            time.sleep(max(0.0, dt - (time.monotonic() - t0)))

    def _step(self, dt, now, jog_was_active):
        self.present.update(self.hw.read_positions())
        self.tick += 1
        if self.tick % 10 == 0:
            self._check_telemetry(now)

        # dead-man: page gone -> hold
        if now - self.client_t > CLIENT_TIMEOUT and any(
                abs(self.target[j] - self.cmd[j]) > 0.05 or self.jog[j] for j in JOINTS):
            self.hold_all()
            self.event("Browser stopped responding: holding position", "warn")

        if self.recording is not None and self.tick % 2 == 0:
            self.recording.append([round(now - self.rec_t0, 3), {j: round(self.present[j], 2) for j in JOINTS}])
            if len(self.recording) > LOOP_HZ // 2 * 180:
                self.rec_stop("")  # 3 min cap
        if self.play and not self.frozen:
            self._replay_step(now)

        jog_active = (now - self.jog_t) < JOG_TIMEOUT and any(self.jog.values())
        if jog_was_active and not jog_active:
            self.hold_all()  # key released -> stop right here

        goals = {}
        ap = self.autopilot
        # the policy was trained on demos moved by hand (often 40-70 deg/s): replaying them at the jog speed
        # (25 deg/s) makes the arm lag far behind what the model expects, so the autopilot has its own cap
        speed = max(self.speed, ap.speed) if ap and ap.running and ap.mode == "live" else self.speed
        for j in JOINTS:
            if not self.torque[j]:
                self.cmd[j] = self.target[j] = self.present[j]
                continue
            if self.frozen:
                pass
            elif jog_active and self.jog[j]:
                self.target[j] = self.clamp(j, self.cmd[j] + self.jog[j] * self.speed * dt)
            # the gripper opened/closed at up to ~100 %/s in the demos: a slow gripper opens too late to grasp
            step = (max(speed, AP_GRIP_SPEED) if j == "gripper" and speed != self.speed else speed) * dt
            new = self.cmd[j] + max(-step, min(step, self.target[j] - self.cmd[j]))
            # never let the command run away from a blocked joint
            if abs(new - self.present[j]) > MAX_FOLLOW_ERR and abs(new - self.present[j]) > abs(self.cmd[j] - self.present[j]):
                new = self.cmd[j]
            self.cmd[j] = self.clamp(j, new)
            goals[j] = self.cmd[j]
        if goals:
            self.hw.write_goals(goals)

        if self.parking:
            self._park_check(now)

    def _park_check(self, now):
        """Finish Park once the body is at 'rest'. The gripper may be jammed on an object or have tripped its
        overload protection: then wait at most PARK_GRIPPER_WAIT s for it instead of holding forever."""
        rest = self.poses["rest"]
        body_ok = all(abs(self.present[j] - rest[j]) < 4 for j in JOINTS if j not in ("wrist_roll", "gripper"))
        if not body_ok:
            self.park_body_t = None
            return
        if self.park_body_t is None:
            self.park_body_t = now
        grip_ok = abs(self.present["gripper"] - rest["gripper"]) < 4
        if not grip_ok and now - self.park_body_t < PARK_GRIPPER_WAIT:
            return
        self.parking = False
        self.hw.torque([j for j in JOINTS if j != "gripper"], False)  # body first: it is resting, nothing drops
        for j in JOINTS:
            if j != "gripper":
                self.torque[j] = False
        try:
            self.hw.torque(["gripper"], False)
            self.torque["gripper"] = False
        except Exception as e:  # noqa: BLE001  e.g. the motor's overload protection has tripped
            self.event(f"Parked, but the gripper motor did not answer ({str(e)[:80]}). Check nothing is stuck in "
                       "the gripper, then unplug the arm's 12 V power for 5 s to reset it.", "error")
            return
        self.event("Parked at 'rest'. Torque OFF." if grip_ok else
                   f"Parked at 'rest'. Torque OFF. (Gripper stopped at {self.present['gripper']:.0f} instead of "
                   f"{rest['gripper']:.0f}: is something in it?)", "info" if grip_ok else "warn")

    def _check_telemetry(self, now):
        telem = self.hw.telemetry()
        for j in JOINTS:
            # median of the last 5 reads: one garbled value can't trigger anything
            self.temp_hist[j].append(telem[j]["temp"])
            telem[j]["temp"] = sorted(self.temp_hist[j])[len(self.temp_hist[j]) // 2]
            t = telem[j]["temp"]
            level = 2 if t >= TEMP_STOP else 1 if t >= TEMP_WARN else 0
            prev = self.temp_level[j]
            if level > prev:  # warn once each time it crosses a threshold upward
                self.event(f"WARNING: {j} is {'HOT' if level == 2 else 'warm'} ({t} C). "
                           f"{'Consider resting it (Park) soon.' if level == 2 else 'Keep an eye on it.'}",
                           "error" if level == 2 else "warn")
                self.temp_level[j] = level
            elif level < prev and t <= (TEMP_STOP if prev == 2 else TEMP_WARN) - 3:  # cooled down
                self.temp_level[j] = level
        self.telem = telem
        for j in JOINTS:
            if j == "gripper" or not self.torque[j]:
                continue
            if self.telem[j]["load"] >= STALL_LOAD:
                self.stall_since[j] = self.stall_since[j] or now
                if now - self.stall_since[j] >= STALL_TIME:
                    self.cmd[j] = self.target[j] = self.present[j]
                    self.jog[j] = 0.0
                    self.stall_since[j] = None
                    self.event(f"Stall guard: {j} was pushing too hard, stopped it", "warn")
            else:
                self.stall_since[j] = None

    def state(self):
        with self.lock:
            r = lambda d: {k: round(v, 1) for k, v in d.items()}
            return {
                "connected": self.connected, "torque": self.torque, "present": r(self.present),
                "target": r(self.target), "cmd": r(self.cmd), "limits": self.limits,
                "speed": self.speed, "max_speed": MAX_SPEED, "tlimit": self.tlimit, "tcap": TORQUE_CAP,
                "telem": self.telem, "poses": self.poses, "frozen": self.frozen, "parking": self.parking,
                "events": list(self.events), "temp_warn": TEMP_WARN, "temp_stop": TEMP_STOP,
                "motions": {n: round(f[-1][0], 1) for n, f in self.motions.items()},
                "recording": None if self.recording is None else
                round(time.monotonic() - self.rec_t0, 1),
                "play": None if not self.play else {
                    "name": self.play["name"], "phase": self.play["phase"], "loop": self.play["loop"],
                    "progress": round(self.play["i"] / max(1, len(self.play["frames"]) - 1), 3)},
            }


# --------------------------------------------------------------------------- camera
class Camera:
    """USB camera -> JPEG frames. Opens only while someone is watching.

    Asks the camera for MJPG (compressed). Over WSL's usbipd link the default raw YUYV
    stream is too heavy, frames arrive cut short and the missing part shows as green.
    """

    def __init__(self, index, width=640, height=480, fps=30):
        self.index, self.size, self.fps_req = index, (width, height), fps
        self.frame, self.users = None, 0
        self.status = {"ok": False, "fps": 0.0, "error": "not started", "format": "", "res": ""}
        self.lock = threading.Lock()

    def _open(self, cv2):
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.index} (attached to WSL with usbipd?)")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        cap.set(cv2.CAP_PROP_FPS, self.fps_req)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        f = int(cap.get(cv2.CAP_PROP_FOURCC))
        self.status["format"] = "".join(chr((f >> 8 * i) & 0xFF) for i in range(4))
        self.status["res"] = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        return cap

    def _run(self):
        import cv2
        cap, fails, n, t_fps = None, 0, 0, time.monotonic()
        while self.users > 0:
            try:
                if cap is None:
                    cap = self._open(cv2)
                ok, img = cap.read()
                if not ok:
                    fails += 1
                    if fails > 30:
                        raise RuntimeError("camera stopped sending frames")
                    time.sleep(0.03)
                    continue
                fails = 0
                self.frame = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                n += 1
                if time.monotonic() - t_fps >= 1:
                    self.status.update(ok=True, error="", fps=round(n / (time.monotonic() - t_fps), 1))
                    n, t_fps = 0, time.monotonic()
            except Exception as e:  # noqa: BLE001
                self.status.update(ok=False, error=str(e), fps=0.0)
                if cap is not None:
                    cap.release()
                cap = None
                time.sleep(2)  # retry
        if cap is not None:
            cap.release()
        self.frame = None
        self.status.update(ok=False, fps=0.0, error="idle")

    def open(self):
        with self.lock:
            self.users += 1
            if self.users == 1:
                threading.Thread(target=self._run, daemon=True).start()

    def close(self):
        with self.lock:
            self.users -= 1


WRIST_CAM_HINT = "USB2.0_CAM1"  # name of the small camera on the gripper; any other USB camera is the 'front' view


def detect_cameras():
    """{name: /dev/videoN} for the cameras attached to WSL. Each USB camera makes two nodes (picture + metadata):
    only index 0 is the picture. The gripper camera is 'wrist'; the next one is 'front' (whole-table view), like
    LIBERO's wrist + agent-view cameras."""
    found = []
    for d in sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:] or 0)):
        try:
            if (d / "index").read_text().strip() != "0":
                continue
            found.append((d.name, (d / "name").read_text().strip()))
        except OSError:
            continue
    cams, others = {}, []
    for dev, name in found:
        if WRIST_CAM_HINT in name and "wrist" not in cams:
            cams["wrist"] = f"/dev/{dev}"
        else:
            others.append(f"/dev/{dev}")
    if "wrist" not in cams and others:  # unknown model of gripper camera: the first one
        cams["wrist"] = others.pop(0)
    for i, dev in enumerate(others):
        cams["front" if i == 0 else f"cam{i + 1}"] = dev
    return cams


# --------------------------------------------------------------------------- autopilot (AI policy)
# Mean joint values at the first frame of the 50 box->tray demos, in the calibration they were
# recorded with. "Measure offsets" compares them with our arm placed in the same start pose.
DEMO_START = {"shoulder_pan": 0.2, "shoulder_lift": -34.6, "elbow_flex": -17.3,
              "wrist_flex": 99.0, "wrist_roll": -89.2, "gripper": 5.2}
POLICY_HZ = 30
AP_SPEED = 50.0          # deg/s cap while the autopilot drives (demos: 90% of motion under 45 deg/s)
AP_SPEED_MAX = 70.0
AP_GRIP_SPEED = 100.0    # %/s gripper cap while the autopilot drives
AP_GRIP_LEAD = 15         # open the gripper this many policy steps (0.5 s) earlier than planned
AP_START_TOL = 6.0       # live run only starts within this many degrees of the demo start pose
PARK_GRIPPER_WAIT = 3.0  # s Park waits for a gripper that cannot reach 'rest' (jammed) before turning off
START_POSE = "record_start"  # saved pose every demo (and autopilot run) starts from


class Tunnel:
    """Keeps the SSH tunnel to the GPU policy server open, so nobody has to type the ssh -L command.

    Every few seconds: if the local port answers, all is well (also when someone opened the tunnel by hand).
    If not, start `ssh -N -L port:127.0.0.1:port host` (key login only, never asks for a password) and
    retry with growing pauses when that fails. ServerAlive options make a dead connection close by itself,
    after which it is reopened. The ssh process is ended when the panel quits.
    """

    def __init__(self, ctl, url, host):
        import atexit
        import urllib.parse

        u = urllib.parse.urlparse(url)
        self.ctl, self.host, self.port = ctl, host, u.port or 80
        self.state, self.proc, self.last_err, self.stopped = "starting", None, None, False
        if u.hostname not in ("127.0.0.1", "localhost"):
            self.state = "not used (policy URL is not local)"
            return
        atexit.register(self.close)
        threading.Thread(target=self._run, daemon=True).start()

    def port_open(self):
        import socket
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=0.5).close()
            return True
        except OSError:
            return False

    def _open(self):
        import subprocess
        cmd = ["ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=10",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
               "-L", f"{self.port}:127.0.0.1:{self.port}", self.host]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, start_new_session=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 15:
            if self.port_open():
                return None
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode(errors="replace").strip().splitlines()
                return err[-1] if err else f"ssh exited with code {self.proc.returncode}"
            time.sleep(0.3)
        return "ssh did not open the port within 15 s"

    def _run(self):
        pause = 5
        while not self.stopped:
            if self.port_open():
                if self.state != "open":
                    self.ctl.event(f"Tunnel to the GPU server ({self.host}) is open")
                self.state, pause = "open", 5
            elif self.proc is not None and self.proc.poll() is None and self.state == "open":
                self.state = "reconnecting"  # ssh alive but port closed: let it settle, then retry
            else:
                if self.proc is not None and self.proc.poll() is None:
                    self.proc.terminate()
                self.state = "opening"
                err = self._open()
                if err is None:
                    self.ctl.event(f"Opened the SSH tunnel to the GPU server ({self.host})")
                    self.state, pause = "open", 5
                else:
                    self.state = f"failed: {err}"
                    if err != self.last_err:
                        self.ctl.event(f"Could not open the SSH tunnel to {self.host}: {err}", "warn")
                    pause = min(60, pause * 2)
                self.last_err = err
            time.sleep(pause)

    def close(self):
        self.stopped = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


class Autopilot:
    """Runs a remote policy (policy_server.py on the GPU, via SSH tunnel) through the panel's safety layer.

    The policy only ever sets joint *targets*; the 50 Hz loop still applies the calibrated limits,
    the speed cap, the follow-error and stall guards. Anything that makes the arm hold (STOP, keys,
    Park, page closed, bus trouble) halts the autopilot.
    Joint values are translated between our calibration and the demos' calibration with fixed
    per-joint offsets: model_value = our_value + offset.
    """

    def __init__(self, ctl, cams, url, path):
        self.ctl, self.cams, self.url, self.path = ctl, cams, url.rstrip("/"), path
        cfg = json.loads(path.read_text()) if path.exists() else {}
        self.task = cfg.get("task", "put the box in the pink tray")
        self.offsets = {j: float(cfg.get("offsets", {}).get(j, 0.0)) for j in JOINTS}
        self.measured = bool(cfg.get("measured", False))
        self.exec_steps = int(cfg.get("exec_steps", 20))
        self.max_seconds = float(cfg.get("max_seconds", 60))
        self.max_jump = float(cfg.get("max_jump", 25))
        self.speed = max(10.0, min(AP_SPEED_MAX, float(cfg.get("speed", AP_SPEED))))
        self.grip_lead = max(0, min(30, int(cfg.get("grip_lead", AP_GRIP_LEAD))))
        self.running, self.mode = False, None
        self.status = {}
        self.fps, self.use_offsets, self.active_offsets = POLICY_HZ, True, dict(self.offsets)
        self.tunnel = None  # set by main()

    def _save(self):
        self.path.write_text(json.dumps({"task": self.task, "offsets": self.offsets, "measured": self.measured,
                                         "exec_steps": self.exec_steps, "max_seconds": self.max_seconds,
                                         "max_jump": self.max_jump, "speed": self.speed, "grip_lead": self.grip_lead}, indent=2))

    def snapshot(self):
        return {"running": self.running, "mode": self.mode, "task": self.task, "offsets": self.offsets,
                "measured": self.measured, "exec_steps": self.exec_steps, "max_seconds": self.max_seconds,
                "max_jump": self.max_jump, "speed": self.speed, "speed_max": AP_SPEED_MAX, "grip_lead": self.grip_lead,
                "start_off": self.start_offset(), "start_tol": AP_START_TOL, "status": self.status}

    def _get(self, path, timeout=2):
        import urllib.request
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read())

    def server_info(self):
        try:
            return {"ok": True, **self._get("/info")}
        except Exception as e:  # noqa: BLE001
            t = self.tunnel.state if self.tunnel else "off (--no-tunnel)"
            hint = ("the tunnel is open, so the policy server on the GPU is not running (tmux so101_policy; "
                    "it is paused while a model trains)" if t == "open" else f"SSH tunnel: {t}")
            return {"ok": False, "error": f"policy server not reachable ({e.__class__.__name__}): {hint}"}

    def models(self):
        try:
            return {"ok": True, **self._get("/models")}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": str(e)}

    def load_model(self, name):
        import urllib.request
        if self.running:
            raise RuntimeError("Stop the autopilot first")
        req = urllib.request.Request(self.url + "/load", json.dumps({"name": name}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            out = json.loads(r.read())
        if "error" in out:
            raise RuntimeError(out["error"])
        self.ctl.event(f"Loading model '{name}' on the GPU server (about 1-2 min)…")

    def configure(self, body):
        if self.running:
            raise RuntimeError("Stop the autopilot before changing settings")
        if "task" in body:
            self.task = str(body["task"]).strip()[:200] or self.task
        if "offsets" in body:
            off = {j: float(body["offsets"][j]) for j in JOINTS}
            if any(abs(v) > 180 for v in off.values()):
                raise RuntimeError("Offsets must be within ±180°")
            self.offsets, self.measured = off, True
        if "exec_steps" in body:
            self.exec_steps = max(5, min(50, int(body["exec_steps"])))
        if "max_seconds" in body:
            self.max_seconds = max(5.0, min(300.0, float(body["max_seconds"])))
        if "speed" in body:
            self.speed = max(10.0, min(AP_SPEED_MAX, float(body["speed"])))
        if "grip_lead" in body:
            self.grip_lead = max(0, min(30, int(body["grip_lead"])))
        self._save()
        self.ctl.event("Autopilot settings saved")

    def start_offset(self):
        """Largest body-joint distance (deg) from the saved demo start pose, or None."""
        pose = self.ctl.poses.get(START_POSE)
        if pose is None or not self.ctl.connected:
            return None
        return round(max(abs(self.ctl.present[j] - pose[j]) for j in JOINTS if j not in ("wrist_roll", "gripper")), 1)

    def measure(self):
        with self.ctl.lock:
            self.ctl._need_conn()
            if self.running:
                raise RuntimeError("Stop the autopilot first")
            p = dict(self.ctl.present)
        self.offsets = {j: round(DEMO_START[j] - p[j], 1) for j in JOINTS}
        self.measured = True
        self._save()
        self.ctl.event("Autopilot offsets measured: " + ", ".join(f"{j} {v:+.1f}" for j, v in self.offsets.items()))
        odd = [j for j in JOINTS if j not in ("wrist_roll", "gripper") and abs(self.offsets[j]) > 20]
        if odd:
            self.ctl.event(f"Check the start pose: large offset on {', '.join(odd)} (expected under 20°)", "warn")

    def start(self, mode):
        if mode not in ("dry", "live"):
            raise RuntimeError("mode must be dry or live")
        info = self.server_info()
        if not info["ok"]:
            raise RuntimeError(info["error"])
        if not info.get("loaded"):
            raise RuntimeError(info.get("error") or f"Policy server is still loading '{info.get('loading')}'")
        need = info.get("cameras") or ["wrist"]  # cameras the loaded model was trained with
        missing = [n for n in need if n not in self.cams]
        if missing:
            raise RuntimeError(f"Model '{info['loaded']}' was trained with camera(s) {', '.join(need)}, "
                               f"but {', '.join(missing)} is not connected (usbipd attach, then restart the panel)")
        cam = {n: self.cams[n] for n in need}
        self.fps = float(info.get("fps", POLICY_HZ))
        self.use_offsets = info.get("calibration", "ours") == "offsets"
        self.active_offsets = dict(self.offsets) if self.use_offsets else {j: 0.0 for j in JOINTS}
        with self.ctl.lock:
            self.ctl._need_conn()
            if self.running:
                raise RuntimeError("Autopilot already running")
            if self.ctl.frozen:
                raise RuntimeError(f"Motion frozen: {self.ctl.frozen}")
            if mode == "live":
                if self.use_offsets and not self.measured:
                    raise RuntimeError("Measure or enter the calibration offsets first")
                off = self.start_offset()
                if not self.use_offsets and off is not None and off > AP_START_TOL:
                    raise RuntimeError(f"The arm is {off:.0f}° away from the start pose every demo began at. "
                                       "Press 'Go to start pose' first (the model only knows that view).")
                self.ctl.parking, self.ctl.play = False, None
                if not all(self.ctl.torque.values()):
                    self.ctl.set_torque("all", True)  # holds where it is: no jump
            self.running, self.mode = True, mode
            self.status = {"phase": "starting", "chunks": 0, "elapsed": 0.0}
        self.ctl.event("Autopilot DRY RUN started (no motion)" if mode == "dry" else
                       f"AUTOPILOT STARTED: '{self.task}' (limit {self.max_seconds:.0f} s, STOP/Space to end)",
                       "info" if mode == "dry" else "warn")
        threading.Thread(target=self._run, args=(cam,), daemon=True).start()

    def halt(self, reason):
        if self.running:
            self.running = False
            self.ctl.event(f"Autopilot stopped: {reason}", "warn")

    def _infer(self, jpegs, state):
        import base64, urllib.request
        body = json.dumps({"state": state, "images_jpeg_b64": {n: base64.b64encode(j).decode() for n, j in jpegs.items()},
                           "task": self.task}).encode()
        req = urllib.request.Request(self.url + "/act", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        if "error" in out:
            raise RuntimeError(out["error"])
        return out

    def _run(self, cams):
        ctl = self.ctl
        for c in cams.values():
            c.open()
        t0 = time.monotonic()
        try:
            while self.running:
                elapsed = time.monotonic() - t0
                if elapsed > self.max_seconds:
                    self._stop_and_hold(f"time limit of {self.max_seconds:.0f} s reached")
                    break
                wait = time.monotonic()
                while any(c.frame is None for c in cams.values()) and self.running and time.monotonic() - wait < 5:
                    time.sleep(0.05)
                dead = [n for n, c in cams.items() if c.frame is None]
                if dead:
                    raise RuntimeError(f"no image from camera {', '.join(dead)}")
                with ctl.lock:
                    present = dict(ctl.present)
                    frame = {n: c.frame for n, c in cams.items()}
                off = self.active_offsets
                out = self._infer(frame, [present[j] + off[j] for j in JOINTS])
                acts = [{j: a[i] - off[j] for i, j in enumerate(JOINTS)} for a in out["actions"]]
                # gripper: open early (the motor needs time to open; a late opening hits the object),
                # close on time: take the more open of 'now' and 'grip_lead steps later' in the plan
                raw_g = [a["gripper"] for a in acts]
                for k, a in enumerate(acts):
                    a["gripper"] = max(raw_g[k], raw_g[min(k + self.grip_lead, len(raw_g) - 1)])
                k_ahead = min(len(acts), self.exec_steps) - 1
                first = {j: round(acts[0][j] - present[j], 1) for j in JOINTS}
                jump = max(abs(first[j]) for j in JOINTS if j != "gripper")
                self.status = {"phase": "dry run: watching only" if self.mode == "dry" else "moving",
                               "chunks": self.status.get("chunks", 0) + 1, "elapsed": round(elapsed, 1),
                               "infer_ms": out.get("infer_ms"), "present": {j: round(present[j], 1) for j in JOINTS},
                               "next": {j: round(acts[0][j], 1) for j in JOINTS},
                               "ahead": {j: round(acts[k_ahead][j], 1) for j in JOINTS},
                               "ahead_s": round((k_ahead + 1) / self.fps, 2), "jump": round(jump, 1),
                               "model": out.get("model"), "offsets_used": self.use_offsets,
                               "jump_ok": jump <= self.max_jump}
                if jump > self.max_jump:
                    if self.mode == "live":
                        self._stop_and_hold(f"model wanted an instant jump of {jump:.0f}° (limit {self.max_jump:.0f}°). "
                                            "The offsets are probably wrong.")
                        break
                if self.mode == "dry":
                    time.sleep(0.3)
                    continue
                tick = time.monotonic()
                for k in range(k_ahead + 1):
                    with ctl.lock:
                        if not self.running:
                            break
                        ctl.set_targets(acts[k])  # clamped to limits; speed-capped by the 50 Hz loop
                    tick += 1 / self.fps
                    time.sleep(max(0.0, tick - time.monotonic()))
        except Exception as e:  # noqa: BLE001
            self._stop_and_hold(f"error: {e}")
        finally:
            for c in cams.values():
                c.close()
            self.running = False
            self.status["phase"] = "stopped"

    def _stop_and_hold(self, reason):
        self.halt(reason)
        with self.ctl.lock:
            if self.ctl.connected:
                self.ctl.hold_all()


# --------------------------------------------------------------------------- demo recording (training data)
DEMO_HZ = 30
DEMO_MAX_S = 180


class DemoRecorder:
    """Records demonstrations for training: wrist image + joint state + action at 30 Hz.

    One folder per episode: recordings/<dataset>/episode_000012/{episode.json, 000000.jpg, ...}
    action = the command sent to the motors when they hold (keys / gamepad / sliders),
             or empty when the arm is limp and moved by hand (the converter then uses the
             position a few frames later, like a leader arm would have commanded).
    Everything is in OUR calibration, so models trained on it need no offsets.
    """

    def __init__(self, ctl, cams, root, robot_id):
        self.ctl, self.cams, self.root, self.robot_id = ctl, cams, Path(root), robot_id
        self.ep = None  # dict while recording

    def _datasets(self):
        out = {}
        if self.root.exists():
            for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
                eps = sorted(d.glob("episode_*/episode.json"))
                tasks, secs, cams = {}, 0.0, {}
                for e in eps:
                    try:
                        m = json.loads(e.read_text())
                    except Exception:  # noqa: BLE001
                        continue
                    tasks[m["task"]] = tasks.get(m["task"], 0) + 1
                    secs += m["n_frames"] / m["fps"]
                    c = " + ".join(m.get("cameras") or ["wrist"])
                    cams[c] = cams.get(c, 0) + 1
                out[d.name] = {"episodes": len(eps), "tasks": tasks, "minutes": round(secs / 60, 1), "cameras": cams}
        return out

    def snapshot(self):
        e = self.ep
        return {"recording": None if e is None else {
                    "dataset": e["dataset"], "task": e["task"], "episode": e["index"],
                    "seconds": round(time.monotonic() - e["t0"], 1), "frames": len(e["frames"]),
                    "images": e["n_img"], "images_per_camera": e["n_imgs"]},
                "datasets": self._datasets()}

    def start(self, dataset, task, limp=False):
        import re
        dataset, task = dataset.strip(), " ".join(task.strip().split())
        if not re.fullmatch(r"[a-z0-9_]{1,40}", dataset):
            raise RuntimeError("Dataset name: lowercase letters, digits and _ only (e.g. box_tray)")
        if len(task) < 4:
            raise RuntimeError("Type the task sentence, e.g. 'put the box in the pink tray'")
        if "wrist" not in self.cams:
            raise RuntimeError("Recording needs the wrist camera")
        cams = dict(self.cams)  # wrist + front (+ any other): all recorded, like LIBERO's two views
        with self.ctl.lock:
            self.ctl._need_conn()
            if self.ep is not None:
                raise RuntimeError("Already recording")
            if self.ctl.autopilot and self.ctl.autopilot.running:
                raise RuntimeError("Stop the autopilot first")
            if limp and any(self.ctl.torque.values()):
                self.ctl.set_torque("all", False)  # the page asked the user to hold the arm first
                self.ctl.event("Arm limp for a hand-guided demo")
            d = self.root / dataset
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("episode_*.partial"):
                shutil.rmtree(old, ignore_errors=True)
            index = 1 + max([int(p.name.split("_")[1]) for p in d.glob("episode_*") if p.name.split("_")[1].isdigit()],
                            default=-1)
            tmp = d / f"episode_{index:06d}.partial"
            tmp.mkdir()
            self.ep = {"dataset": dataset, "task": task, "index": index, "dir": tmp, "frames": [], "n_img": 0,
                       "n_imgs": {n: 0 for n in cams}, "t0": time.monotonic(), "stop": threading.Event(), "cams": cams}
        for c in cams.values():
            c.open()
        threading.Thread(target=self._run, daemon=True).start()
        self.ctl.event(f"REC demo {dataset} #{index}: '{task}'", "warn")

    def _run(self):
        e, ctl = self.ep, self.ctl
        last, names, tick = {}, {}, time.monotonic()
        while not e["stop"].is_set():
            if time.monotonic() - e["t0"] > DEMO_MAX_S:
                ctl.event(f"Demo reached {DEMO_MAX_S} s: stopped recording (press Save or Discard)", "warn")
                break
            for cn, cam in e["cams"].items():
                frame = cam.frame
                if frame is not None and frame is not last.get(cn):
                    k = e["n_imgs"][cn]
                    names[cn] = f"{k:06d}.jpg" if cn == "wrist" else f"{cn}_{k:06d}.jpg"
                    (e["dir"] / names[cn]).write_bytes(frame)
                    e["n_imgs"][cn] = k + 1
                    last[cn] = frame
            e["n_img"] = e["n_imgs"]["wrist"]
            if len(names) == len(e["cams"]):  # a frame only once every camera has sent a picture
                with ctl.lock:
                    on = all(ctl.torque.values())
                    e["frames"].append({"t": round(time.monotonic() - e["t0"], 4), "img": names["wrist"],
                                        "imgs": dict(names),
                                        "state": [round(ctl.present[j], 3) for j in JOINTS],
                                        "action": [round(ctl.cmd[j], 3) for j in JOINTS] if on else None})
            tick += 1 / DEMO_HZ
            time.sleep(max(0.0, tick - time.monotonic()))
        e["stopped"] = True

    def _finish(self):
        e = self.ep
        if e is None:
            raise RuntimeError("Not recording")
        e["stop"].set()
        for _ in range(50):
            if e.get("stopped"):
                break
            time.sleep(0.02)
        for c in e["cams"].values():
            c.close()
        self.ep = None
        return e

    def save(self):
        e = self._finish()
        dead = [n for n, k in e["n_imgs"].items() if k == 0]
        if dead or not e["frames"]:
            shutil.rmtree(e["dir"], ignore_errors=True)
            raise RuntimeError(f"No images from camera(s) {', '.join(dead) or '?'}: check them in the Camera card "
                               "(attached with usbipd? another program using it?). Demo discarded.")
        if len(e["frames"]) < DEMO_HZ:
            shutil.rmtree(e["dir"], ignore_errors=True)
            raise RuntimeError("Demo shorter than 1 s: discarded")
        cal = Path.home() / f".cache/huggingface/lerobot/calibration/robots/so_follower/{self.robot_id}.json"
        meta = {"task": e["task"], "dataset": e["dataset"], "fps": DEMO_HZ, "robot_type": "so_follower",
                "calibration_id": self.robot_id, "calibration": json.loads(cal.read_text()) if cal.exists() else None,
                "joints": JOINTS, "n_frames": len(e["frames"]), "n_images": e["n_img"],
                "cameras": list(e["cams"]), "n_images_per_camera": e["n_imgs"],
                "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"), "frames": e["frames"]}
        (e["dir"] / "episode.json").write_text(json.dumps(meta))
        final = e["dir"].with_name(e["dir"].name.replace(".partial", ""))
        e["dir"].rename(final)
        self.ctl.event(f"Saved demo {e['dataset']} #{e['index']} ({len(e['frames']) / DEMO_HZ:.1f} s, "
                       + ", ".join(f"{n} {k}" for n, k in e["n_imgs"].items()) + " images)")

    def discard(self):
        e = self._finish()
        shutil.rmtree(e["dir"], ignore_errors=True)
        self.ctl.event(f"Discarded demo {e['dataset']} #{e['index']}", "warn")


# --------------------------------------------------------------------------- training on the GPU server
class Trainer:
    """'Send to GPU & train' from the page: runs train_on_server.sh (uploads the recordings, starts training in
    tmux on the server, so the laptop may then be closed), then follows the server's logs every 30 s."""
    STATE = HERE / "train_state.json"

    def __init__(self, ctl, host):
        self.ctl, self.host = ctl, host
        self.remote = os.environ.get("SO101_REMOTE", "/mnt/disk2/tushaar/so101_system")
        self.out, self.progress, self.error = deque(maxlen=14), "", ""
        self.name, self.steps, self.datasets, self.state = None, 0, [], "idle"  # idle|uploading|training|done|failed
        self.hours = 0  # or: fit everything into this many hours
        self.passes = 0  # how often to go through all demos (the server works out the steps)
        try:
            st = json.loads(self.STATE.read_text())
            self.name, self.steps, self.datasets, self.state = st["name"], st["steps"], st["datasets"], st["state"]
            self.passes, self.hours = st.get("passes", 0), st.get("hours", 0)
            if self.state == "uploading":  # the panel was closed during the upload: unknown, look at the server
                self.state = "training"
            if self.state == "training":
                threading.Thread(target=self._follow, daemon=True).start()
        except (OSError, ValueError, KeyError):
            pass

    def _save(self):
        self.STATE.write_text(json.dumps({"name": self.name, "steps": self.steps, "datasets": self.datasets,
                                          "passes": self.passes, "hours": self.hours, "state": self.state}))

    def snapshot(self):
        return {"state": self.state, "name": self.name, "steps": self.steps, "passes": self.passes, "hours": self.hours,
                "datasets": self.datasets, "recipe": 3, "out": list(self.out), "progress": self.progress, "error": self.error}

    def start(self, name, datasets, passes=4, start="auto", hours=0):
        """passes: how often to go through all demos. start: auto (our newest fitting model), fresh, or a model name."""
        import re, subprocess
        name = str(name).strip()
        if not re.fullmatch(r"[a-z0-9_]{1,30}", name):
            raise RuntimeError("Model name: lowercase letters, digits and _ only (e.g. v2)")
        datasets = [str(d) for d in datasets or []]
        if not datasets or not all(re.fullmatch(r"[a-z0-9_]{1,40}", d) for d in datasets):
            raise RuntimeError("Tick at least one dataset to train on")
        passes, hours = float(passes), float(hours)
        if hours and not 3 <= hours <= 72:
            raise RuntimeError("Hours: between 3 and 72")
        if not 0.5 <= passes <= 10:
            raise RuntimeError("Passes over the demos: between 0.5 and 10")
        if not re.fullmatch(r"[A-Za-z0-9_]{1,40}", str(start)) or start == name:
            raise RuntimeError("Give the new model another name than the model it starts from")
        if self.state in ("uploading", "training"):
            raise RuntimeError(f"'{self.name}' is still {self.state}: wait for it to finish")
        self.name, self.steps, self.datasets, self.state = name, 0, datasets, "uploading"
        self.passes, self.hours = passes, hours
        self.out.clear(); self.progress = self.error = ""
        self._save()
        cmd = ["bash", str(HERE / "train_on_server.sh"), name, "--no-siddharth", "--only", ",".join(datasets)]
        env = {**os.environ, "PASSES": str(passes), "HOURS": str(hours), "START": str(start), "SO101_SERVER": self.host, "SO101_REMOTE": self.remote}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                start_new_session=True)
        self.ctl.event(f"Training '{name}' on {', '.join(datasets)}: uploading the demos to the GPU server…")
        threading.Thread(target=self._upload, args=(proc,), daemon=True).start()

    def _upload(self, proc):
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                self.out.append(line[:200])
        code = proc.wait()
        if code == 0:
            self.state = "training"
            self.ctl.event(f"'{self.name}' is training on the GPU server. The laptop can be closed; the Autopilot is unavailable until it ends.", "warn")
            self._save()
            self._follow()
        else:
            self.state, self.error = "failed", (self.out[-1] if self.out else f"exit {code}")
            self.ctl.event(f"Sending '{self.name}' to the GPU failed: {self.error}", "error")
            self._save()

    def _follow(self):
        import subprocess
        R, n = self.remote, self.name
        cmd = (f"tail -n 1 {R}/logs/pipeline_{n}.log; echo @@; "
               f"grep -ao '[0-9]*/[0-9]* \\[[^]]*step[^]]*\\]' {R}/logs/train_{n}.log 2>/dev/null | tail -n 1; echo @@; "
               f"tail -c 3000 {R}/logs/console_{n}.log 2>/dev/null | tr '\\r' '\\n' | grep -a -E 'Error|Traceback|failed' | tail -n 1")
        while self.state == "training":
            try:
                r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", self.host, cmd],
                                   capture_output=True, text=True, timeout=40)
                last, prog, err = (r.stdout.split("@@") + ["", "", ""])[:3]
                last, prog, err = last.strip(), prog.strip(), err.strip()
                self.progress = (prog + "  ·  " if prog else "") + last[9:] if last else prog
                if "DONE" in last:
                    self.state = "done"
                    self.ctl.event(f"Training '{n}' finished: {last.split('DONE: ')[-1]}")
                    self._save()
                    return
                if err and ("failed" in last or "Traceback" in err or "SystemExit" in err):
                    self.state, self.error = "failed", err[:200]
                    self.ctl.event(f"Training '{n}' failed on the server: {self.error}", "error")
                    self._save()
                    return
            except Exception:  # noqa: BLE001  offline for a moment: try again later
                pass
            time.sleep(30)


# --------------------------------------------------------------------------- web server
def make_handler(ctl, cams, ap, rec, trainer):

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write((HERE / "index.html").read_bytes())  # re-read: page edits need only a reload
            elif self.path == "/api/state":
                ctl.touch()
                s = ctl.state()
                s["cams"] = {n: c.status for n, c in cams.items()}
                s["autopilot"] = ap.snapshot()
                s["demo"] = rec.snapshot()
                s["train"] = trainer.snapshot()
                self._json(s)
            elif self.path == "/api/ap/info":
                self._json(ap.server_info())
            elif self.path == "/api/ap/models":
                self._json(ap.models())
            elif self.path == "/ap/reference.jpg":
                f = HERE / "autopilot_reference.jpg"
                if not f.exists():
                    return self.send_error(404)
                b = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif self.path == "/api/cameras":
                self._json(list(cams))
            elif self.path.startswith("/camera/"):
                self._stream(self.path.split("/")[2].split("?")[0])
            else:
                self.send_error(404)

        def _stream(self, name):
            cam = cams.get(name)
            if cam is None:
                return self.send_error(404)
            cam.open()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                while True:
                    f = cam.frame
                    if f:
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n")
                    time.sleep(1 / 15)
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                cam.close()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            ctl.touch()
            routes = {
                "/api/connect": lambda: ctl.connect(),
                "/api/disconnect": lambda: ctl.disconnect(),
                "/api/torque": lambda: ctl.set_torque(body["joint"], bool(body["on"])),
                "/api/jog": lambda: ctl.set_jog(body.get("jog", {})),
                "/api/target": lambda: ctl.set_targets(body.get("targets", {})),
                "/api/stop": lambda: ctl.stop(),
                "/api/speed": lambda: ctl.set_speed(body["speed"]),
                "/api/torque_limit": lambda: ctl.set_torque_limit(body["joint"], body["value"]),
                "/api/pose/save": lambda: ctl.save_pose(body["name"]),
                "/api/pose/go": lambda: ctl.go_pose(body["name"]),
                "/api/pose/delete": lambda: ctl.delete_pose(body["name"]),
                "/api/park": lambda: ctl.park(),
                "/api/start_pose/save": lambda: ctl.save_pose(START_POSE),
                "/api/start_pose/go": lambda: ctl.go_start(),
                "/api/clear_freeze": lambda: ctl.clear_freeze(),
                "/api/rec/start": lambda: ctl.rec_start(),
                "/api/rec/stop": lambda: ctl.rec_stop(body.get("name", "")),
                "/api/rec/cancel": lambda: ctl.rec_cancel(),
                "/api/motion/play": lambda: ctl.play_motion(body["name"], body.get("loop", False),
                                                            body.get("rate", 1.0)),
                "/api/motion/delete": lambda: ctl.delete_motion(body["name"]),
                "/api/ap/config": lambda: ap.configure(body),
                "/api/ap/measure": lambda: ap.measure(),
                "/api/ap/start": lambda: ap.start(body.get("mode", "dry")),
                "/api/ap/stop": lambda: ap.halt("stopped from the page"),
                "/api/ap/load": lambda: ap.load_model(body["name"]),
                "/api/demo/start": lambda: rec.start(body.get("dataset", ""), body.get("task", ""), bool(body.get("limp"))),
                "/api/demo/save": lambda: rec.save(),
                "/api/demo/discard": lambda: rec.discard(),
                "/api/train/start": lambda: trainer.start(body.get("name"), body.get("datasets"), body.get("passes", 4), body.get("start", "auto"),
                                                           body.get("hours", 0)),
            }
            fn = routes.get(self.path)
            if fn is None:
                return self.send_error(404)
            try:
                fn()
                self._json({"ok": True})
            except Exception as e:  # noqa: BLE001
                ctl.event(f"Error: {e}", "error")
                self._json({"ok": False, "error": str(e)}, 400)

    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyACM0", help="serial port of the follower arm")
    ap.add_argument("--id", default=os.environ.get("SO101_ARM_ID", "tushaar_so101_follower"),
                    help="calibration id (default: $SO101_ARM_ID, else the lab arm, see calibration/)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to serve on. Default: this computer only. Anything else lets other "
                         "devices on your network drive the arm: only do that on a network you trust.")
    ap.add_argument("--sim", action="store_true", help="simulate the arm (no hardware)")
    ap.add_argument("--camera", action="append", default=None, metavar="NAME=INDEX",
                    help="e.g. --camera wrist=/dev/video0 --camera front=/dev/video2. Default: found automatically")
    ap.add_argument("--no-camera", action="store_true", help="don't show any camera")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--policy-url", default="http://127.0.0.1:8770",
                    help="AI policy server for the Autopilot (reached through an SSH tunnel)")
    ap.add_argument("--tunnel-host", default=os.environ.get("SO101_SERVER", "so101-gpu"),
                    help="ssh host the panel opens the policy tunnel to (default: so101-gpu)")
    ap.add_argument("--no-tunnel", action="store_true", help="do not open the SSH tunnel automatically")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    hw = FakeHardware() if a.sim else Hardware(a.port, a.id)
    ctl = Controller(hw, HERE / ("poses_sim.json" if a.sim else "poses.json"))
    cams = {}
    if a.camera is None:
        found = {} if a.no_camera else detect_cameras()
        a.camera = [f"{n}={dev}" for n, dev in found.items()]
    for spec in a.camera:
        name, idx = spec.split("=")
        cams[name] = Camera(int(idx) if idx.isdigit() else idx)
    print("  cameras: " + (", ".join(f"{n} = {c.index}" for n, c in cams.items()) or "none"))
    pilot = Autopilot(ctl, cams, a.policy_url, HERE / ("autopilot_sim.json" if a.sim else "autopilot.json"))
    if not a.no_tunnel:
        pilot.tunnel = Tunnel(ctl, a.policy_url, a.tunnel_host)
    ctl.autopilot = pilot
    recorder = DemoRecorder(ctl, cams, HERE.parent / ("recordings_sim" if a.sim else "recordings"), a.id)
    trainer = Trainer(ctl, a.tunnel_host)
    srv = ThreadingHTTPServer((a.host, a.http_port), make_handler(ctl, cams, pilot, recorder, trainer))
    srv.daemon_threads = True
    print(f"\n  SO-101 control panel {'(SIMULATION) ' if a.sim else ''}-> open http://localhost:{a.http_port}\n"
          f"  Ctrl+C quits (the arm keeps holding its pose; use Park in the page to lay it down)\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with ctl.lock:
            ctl.hold_all()
        ctl.disconnect()
        print("Stopped. If torque was on, the arm is still holding its pose.")


if __name__ == "__main__":
    main()
