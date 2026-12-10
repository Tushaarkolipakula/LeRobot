#!/usr/bin/env python3
"""Record (wrist image, joint reading) pairs from the running control panel. Read-only: never moves the arm.

Move the LIMP arm slowly by hand over the table while it runs (like doing the task: above the
box, above the tray, lower and higher, gripper open and closed). Keep your hand out of the
camera's view as much as you can.

  python3 capture_samples.py --seconds 60 --out ~/so101_control/offset_samples/run1
"""
import argparse, json, threading, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--panel", default="http://127.0.0.1:8765")
ap.add_argument("--seconds", type=float, default=60)
ap.add_argument("--hz", type=float, default=4)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
a.out = a.out.expanduser(); a.out.mkdir(parents=True, exist_ok=False)

latest = {"jpg": None}


def stream():
    buf = b""
    with urllib.request.urlopen(a.panel + "/camera/wrist", timeout=10) as r:
        while True:
            buf += r.read(16384)
            s = buf.find(b"\xff\xd8"); e = buf.find(b"\xff\xd9", s + 2)
            if s >= 0 and e > s:
                latest["jpg"] = buf[s:e + 2]; buf = buf[e + 2:]


threading.Thread(target=stream, daemon=True).start()
state = lambda: json.loads(urllib.request.urlopen(a.panel + "/api/state", timeout=3).read())
s0 = state()
if not s0["connected"]:
    raise SystemExit("Connect the arm in the panel first.")
if any(s0["torque"].values()):
    print("Note: some motors are holding. For moving by hand, make the arm limp (support it first!).")
while latest["jpg"] is None:
    time.sleep(0.1)
samples, t_end = [], time.monotonic() + a.seconds
print(f"Recording {a.seconds:.0f} s: move the arm slowly by hand now…")
while time.monotonic() < t_end:
    jpg, s = latest["jpg"], state()
    name = f"{len(samples):04d}.jpg"
    (a.out / name).write_bytes(jpg)
    samples.append({"image": name, "present": s["present"], "t": round(time.time(), 2)})
    left = t_end - time.monotonic()
    print(f"\r  {len(samples)} samples, {left:4.0f} s left ", end="", flush=True)
    time.sleep(1 / a.hz)
(a.out / "samples.json").write_text(json.dumps(samples))
print(f"\nSaved {len(samples)} samples to {a.out}")
