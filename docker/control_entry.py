"""In-container real-time permission check, then explicit local controller launch."""
import argparse
import ctypes
import os
from pathlib import Path
import resource

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--robot-ip', required=True)
parser.add_argument('--controllers-yaml', required=True)
args = parser.parse_args()
if Path('/sys/kernel/realtime').read_text().strip() != '1':
    raise SystemExit('The running host kernel is not PREEMPT_RT')
if not Path(args.controllers_yaml).is_file():
    raise SystemExit('Session controller configuration is missing')
if resource.getrlimit(resource.RLIMIT_RTPRIO)[0] < 97:
    raise SystemExit('Container rtprio limit is below controller priority 97')
old_policy, old_param = os.sched_getscheduler(0), os.sched_getparam(0)
try:
    os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(97))
finally:
    os.sched_setscheduler(0, old_policy, old_param)
libc = ctypes.CDLL(None, use_errno=True)
if libc.mlockall(1) != 0:  # MCL_CURRENT on this short-lived probe only
    raise SystemExit(f'Cannot lock memory: errno {ctypes.get_errno()}')
libc.munlockall()
os.execvp('ros2', ['ros2', 'launch',
    '/workspace/daniel_ws/franka_stream/two_vase_session.launch.py',
    'robot_ip:=' + args.robot_ip, 'controllers_yaml:=' + args.controllers_yaml])
