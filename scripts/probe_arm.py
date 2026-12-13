#!/usr/bin/env python3
"""Read-only health check of an SO-101 follower arm (LeRobot 0.4.4).

Writes NOTHING to the motors and never changes torque, so the arm does not move.
Prints: torque state, whether the motors match your calibration file, joint positions
(degrees, gripper 0-100), temperatures, supply voltage and torque limits.

  ~/so101_control/.venv/bin/python scripts/probe_arm.py --port /dev/ttyACM0 --id tushaar_so101_follower
"""
import argparse
import os

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--port", default="/dev/ttyACM0")
ap.add_argument("--id", default=os.environ.get("SO101_ARM_ID", "tushaar_so101_follower"),
                help="calibration id (default: $SO101_ARM_ID, else the lab arm, see calibration/)")
a = ap.parse_args()

robot = SO101Follower(SO101FollowerConfig(port=a.port, id=a.id, use_degrees=True))
if not robot.calibration:
    raise SystemExit(f"No calibration file for id '{a.id}'. Lab arm: run  bash scripts/install_calibration.sh  "
                     "Your own arm: calibrate it and set SO101_ARM_ID. Both are in README A4.")
bus = robot.bus
bus.connect()
try:
    print("torque_enable :", bus.sync_read("Torque_Enable", normalize=False))
    print("calibrated    :", bus.is_calibrated)
    print("position      :", {k: round(v, 1) for k, v in bus.sync_read("Present_Position").items()})
    print("temperature C :", bus.sync_read("Present_Temperature", normalize=False))
    print("voltage V     :", {k: v / 10 for k, v in bus.sync_read("Present_Voltage", normalize=False).items()})
    print("max torque    :", bus.sync_read("Max_Torque_Limit", normalize=False), "(1000 = 100%)")
finally:
    bus.port_handler.closePort()  # close without touching torque
