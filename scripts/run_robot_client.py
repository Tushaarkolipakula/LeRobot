#!/usr/bin/env python3
"""LeRobot 0.4.4 async robot client, with all robot types registered.

The built-in client fails with `invalid choice: 'so101_follower'` because the robot
config classes aren't imported. This imports them, then starts the normal client.
All arguments are passed through. See docs/GPU_SERVER.md for a full command.
"""
import importlib
import pkgutil

import lerobot.robots as robots_pkg

for m in pkgutil.iter_modules(robots_pkg.__path__):
    try:
        importlib.import_module(f"lerobot.robots.{m.name}")
    except Exception as e:  # noqa: BLE001  (some robots need optional extras)
        print(f"[skip] {m.name}: {e}")

from lerobot.async_inference.robot_client import async_client  # noqa: E402

async_client()
