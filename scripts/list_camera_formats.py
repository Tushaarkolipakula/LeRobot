#!/usr/bin/env python3
"""List every /dev/video* device and the pixel formats it supports (Linux / WSL).

Needs no extra packages and doesn't start streaming, so it works even while another
program uses the camera. If a camera offers 'Motion-JPEG [MJPG]', use MJPG over WSL:
raw YUYV is too heavy for usbipd and shows up as green, broken frames.

  python3 scripts/list_camera_formats.py
"""
import fcntl, struct, os, glob
VIDIOC_ENUM_FMT = 0xC0405602
VIDIOC_QUERYCAP = 0x80685600
for dev in sorted(glob.glob("/dev/video*")):
    name = open(f"/sys/class/video4linux/{os.path.basename(dev)}/name").read().strip()
    fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
    cap = bytearray(104); fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)
    devcaps = struct.unpack_from("I", cap, 88)[0]
    fmts = []
    i = 0
    while True:
        buf = bytearray(struct.pack("II", i, 1) + b"\0" * 56)
        try: fcntl.ioctl(fd, VIDIOC_ENUM_FMT, buf)
        except OSError: break
        fmts.append(buf[12:44].split(b"\0")[0].decode() + " [" + bytes(buf[44:48]).decode() + "]")
        i += 1
    os.close(fd)
    print(dev, name, "capture" if devcaps & 1 else "metadata-only", fmts)
