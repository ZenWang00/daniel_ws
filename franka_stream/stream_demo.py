#!/usr/bin/env python3
"""Streaming demo: circle in the horizontal plane, starting and ending at the current pose.

    ./stream_demo.py [radius_m=0.05] [period_s=6] [laps=2] [rate_hz=50]

Orientation is kept. Ctrl+C stops streaming: the robot brakes and holds (watchdog 0.2 s).
"""
import sys
import time

import numpy as np

from franka_client import Franka

radius, period, laps, rate = ([float(a) for a in sys.argv[1:5]] + [0.05, 6, 2, 50][len(sys.argv) - 1:])[:4]
r = Franka()
start, quat = r.pose()
center = start - [radius, 0, 0]          # the circle passes through the start pose
print(f'circle r={radius} m, {period} s/lap, {laps:g} laps, {rate:g} Hz from {np.round(start, 3)}')
try:
    t0 = time.monotonic()
    while (t := time.monotonic() - t0) < laps * period:
        a = 2 * np.pi * t / period
        r.stream(center + radius * np.array([np.cos(a), np.sin(a), 0]), quat)
        time.sleep(1 / rate)
    r.move_to(start, quat)
    print('done, error', round(float(np.linalg.norm(r.pose()[0] - start)) * 1000, 1), 'mm')
except KeyboardInterrupt:
    print('stopped: the robot brakes and holds')
r.shutdown()
