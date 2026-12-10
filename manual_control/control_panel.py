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
            raise RuntimeError(f"No calibration file found for id '{robot_id}'. Run lerobot-calibrate first.")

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
        from lerobot.motors.feetech import OperatingMode

        self.bus.connect()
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
        return self.bus.sync_read("Present_Position")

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
        self.frozen = None          # reason string while motion is frozen
        self.errors = 0
        self.events = deque(maxlen=40)
        self.tick = 0
        self.motions_path = poses_path.with_name(poses_path.stem.replace("poses", "motions") + ".json")
        self.motions = json.loads(self.motions_path.read_text()) if self.motions_path.exists() else {}
        self.recording = None       # list of [t, {joint: pos}] while teaching
        self.rec_t0 = 0.0
        self.play = None            # playback state dict
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- helpers
    def event(self, msg, level="info"):
        log.info(msg)
        self.events.appendleft({"t": time.strftime("%H:%M:%S"), "msg": msg, "level": level})

    def clamp(self, j, v):
        lo, hi = self.limits.get(j, (-180, 180))
        return max(lo, min(hi, float(v)))

    def hold_all(self):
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

    def delete_pose(self, name):
        with self.lock:
            self.poses.pop(name, None)
            self._save_poses()

    def park(self):
        with self.lock:
            if "rest" not in self.poses:
                raise RuntimeError("No 'rest' pose saved")
            self.frozen = None  # Park must always be possible
            self.set_targets(self.poses["rest"])
            self.parking = True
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
        for j in JOINTS:
            if not self.torque[j]:
                self.cmd[j] = self.target[j] = self.present[j]
                continue
            if self.frozen:
                pass
            elif jog_active and self.jog[j]:
                self.target[j] = self.clamp(j, self.cmd[j] + self.jog[j] * self.speed * dt)
            step = self.speed * dt
            new = self.cmd[j] + max(-step, min(step, self.target[j] - self.cmd[j]))
            # never let the command run away from a blocked joint
            if abs(new - self.present[j]) > MAX_FOLLOW_ERR and abs(new - self.present[j]) > abs(self.cmd[j] - self.present[j]):
                new = self.cmd[j]
            self.cmd[j] = self.clamp(j, new)
            goals[j] = self.cmd[j]
        if goals:
            self.hw.write_goals(goals)

        if self.parking and all(abs(self.present[j] - self.poses["rest"][j]) < 4 for j in JOINTS if j != "wrist_roll"):
            self.parking = False
            self.hw.torque(JOINTS, False)
            for j in JOINTS:
                self.torque[j] = False
            self.event("Parked at 'rest'. Torque OFF.")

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


# --------------------------------------------------------------------------- web server
def make_handler(ctl, cams):
    page = (HERE / "index.html").read_bytes()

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
                self.wfile.write(page)
            elif self.path == "/api/state":
                ctl.touch()
                s = ctl.state()
                s["cams"] = {n: c.status for n, c in cams.items()}
                self._json(s)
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
                "/api/clear_freeze": lambda: ctl.clear_freeze(),
                "/api/rec/start": lambda: ctl.rec_start(),
                "/api/rec/stop": lambda: ctl.rec_stop(body.get("name", "")),
                "/api/rec/cancel": lambda: ctl.rec_cancel(),
                "/api/motion/play": lambda: ctl.play_motion(body["name"], body.get("loop", False),
                                                            body.get("rate", 1.0)),
                "/api/motion/delete": lambda: ctl.delete_motion(body["name"]),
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
    ap.add_argument("--id", default="tushaar_so101_follower", help="calibration id (default: the lab arm, see calibration/)")
    ap.add_argument("--sim", action="store_true", help="simulate the arm (no hardware)")
    ap.add_argument("--camera", action="append", default=None, metavar="NAME=INDEX",
                    help="e.g. --camera wrist=0 (repeatable). Default: wrist=0 if /dev/video0 exists")
    ap.add_argument("--no-camera", action="store_true", help="don't show any camera")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="address to serve on. Default: this computer only. Anything else lets other "
                         "devices on your network drive the arm: only do that on a network you trust.")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    hw = FakeHardware() if a.sim else Hardware(a.port, a.id)
    ctl = Controller(hw, HERE / ("poses_sim.json" if a.sim else "poses.json"))
    cams = {}
    if a.camera is None:
        a.camera = [] if a.no_camera or not Path("/dev/video0").exists() else ["wrist=0"]
    for spec in a.camera:
        name, idx = spec.split("=")
        cams[name] = Camera(int(idx) if idx.isdigit() else idx)
    srv = ThreadingHTTPServer((a.host, a.http_port), make_handler(ctl, cams))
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
