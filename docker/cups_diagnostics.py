"""Bounded, read-only controller log collection from the station host over SSH.

This never starts, stops, recovers, or deploys a controller. A log file is
evidence, not proof that the controller is active or that a target executed.
"""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import time


# Kept self-contained so the robot PC needs only Python, not a deployed helper.
# Read only named controller logs, process identities, and Ruckig package metadata.
REMOTE_SOURCE = r'''
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

request = json.load(sys.stdin)
home = Path.home()
root = home / '.ros/log'
limit = 65536
processes = []
for item in Path('/proc').iterdir():
    if not item.name.isdecimal():
        continue
    try:
        executable = (item / 'cmdline').read_bytes().split(b'\0', 1)[0].decode()
        if Path(executable).name != 'ros2_control_node':
            continue
        fields = (item / 'stat').read_text().rsplit(')', 1)[1].split()
        processes.append({'pid': int(item.name), 'start_ticks': int(fields[19]),
                          'executable': executable})
    except (OSError, ValueError, IndexError, UnicodeError):
        continue

def metadata(path):
    # Do not follow symlinks or accept paths outside the ROS log directory.
    if path.is_symlink() or path.parent != root:
        return None
    try:
        st = path.stat()
        if not path.is_file():
            return None
        pids = [p['pid'] for p in processes
                if ('_' + str(p['pid']) + '_') in path.name
                or path.name.endswith('_' + str(p['pid']) + '.log')]
        return {'name': path.name, 'path': str(path), 'device': st.st_dev,
                'inode': st.st_ino, 'size': st.st_size, 'mtime_ns': st.st_mtime_ns,
                'filename_matching_pids': pids}
    except OSError:
        return None

available = [m for p in root.glob('ros2_control_node_*.log')
             if (m := metadata(p)) is not None]
available.sort(key=lambda m: m['mtime_ns'], reverse=True)
current = [m for m in available if m['filename_matching_pids']][:3]
if not current:
    current = available[:1]
baseline = request.get('baseline') or {}
old = {m['name']: m for m in baseline.get('logs', [])}
selected = {m['name']: m for m in available if m['name'] in old}
for m in current:
    selected.setdefault(m['name'], m)
for m in available:
    if baseline.get('remote_time') is not None and m['mtime_ns'] / 1e9 >= baseline['remote_time']:
        selected.setdefault(m['name'], m)
    if len(selected) >= 4:
        break

result = {'schema': 1, 'status': 'ok', 'remote_time': time.time(),
          'hostname': socket.gethostname(), 'processes': processes,
          'clock_note': 'Remote wall clock; do not subtract from station timestamps without clock synchronization.',
          'process_note': 'Process presence and PID-shaped filenames do not prove controller lifecycle state.',
          'logs': []}
for m in list(selected.values())[:4]:
    previous = old.get(m['name'])
    same = bool(previous and all(previous.get(k) == m[k] for k in ('device', 'inode')))
    m['origin'] = ('baseline_log' if same else 'replaced_baseline_log' if previous
                   else 'other_log_modified_since_baseline' if baseline.get('remote_time') is not None
                   and m['mtime_ns'] / 1e9 >= baseline['remote_time']
                   else 'unattributed_current_log')
    if request.get('phase') == 'failure':
        try:
            with (root / m['name']).open('rb') as stream:
                st = os.fstat(stream.fileno())
                if (st.st_dev, st.st_ino) != (m['device'], m['inode']):
                    m['read_error'] = 'Log replaced while collecting; no bytes attributed to the old identity'
                else:
                    m['size'] = st.st_size
                    start = max(0, st.st_size - limit)
                    stream.seek(start)
                    data = stream.read(limit)
                    m['byte_start'], m['byte_end'] = start, start + len(data)
                    m['truncated'] = start > 0
                    if same:
                        offset = previous['size']
                        m['baseline_offset'] = offset
                        m['truncated_since_baseline'] = start > offset
                        m['includes_pre_session_context'] = start < offset
                        m['shrunk_since_baseline'] = st.st_size < offset
                        if st.st_size >= offset:
                            new_start = max(start, offset)
                            appended = data[new_start - start:]
                            if new_start > 0:
                                stream.seek(new_start - 1)
                                if stream.read(1) != b'\n':
                                    appended = appended.partition(b'\n')[2]
                            m['appended_text'] = appended.decode('utf-8', errors='replace')
                    m['text'] = data.decode('utf-8', errors='replace')
        except OSError as exc:
            m['read_error'] = str(exc)
    result['logs'].append(m)
result['missing_baseline_logs'] = sorted(set(old) - {m['name'] for m in available})
result['process_identities_changed'] = (sorted((p['pid'], p['start_ticks']) for p in processes)
    != sorted((p['pid'], p['start_ticks']) for p in baseline.get('processes', []))) if baseline else None
if request.get('phase') == 'baseline':
    try:
        p = subprocess.run(['dpkg-query', '-W', '-f=${Package}\t${Version}\n', 'ros-jazzy-ruckig'],
                           capture_output=True, text=True, timeout=1)
        result['ruckig_package'] = p.stdout.strip()[:4096] if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        result['ruckig_package'] = None
    cache = home / 'franka_stream_ws/build/franka_stream/CMakeCache.txt'
    try:
        result['ruckig_cmake_dir'] = next((line for line in cache.read_text().splitlines()
                                         if line.startswith('ruckig_DIR:')), None)
    except OSError:
        result['ruckig_cmake_dir'] = None
    result['version_note'] = 'Installed package/build metadata, not verification of the library loaded by this process.'
print(json.dumps(result))
'''


def capture(session: Path, env: dict[str, str], phase: str) -> dict:
    """Collect evidence before launch or after failure; never mask the run result."""
    if phase not in ('baseline', 'failure'):
        raise ValueError('Unknown diagnostic phase')
    record = {'schema': 1, 'phase': phase, 'station_started_at': time.time(),
              'station_started_monotonic': time.monotonic()}
    try:
        target = env.get('FRANKA_PC') or 'franka@' + env.get('DANIEL_ROBOT_PC_IP', '192.168.50.1')
        if target.startswith('-') or any(c.isspace() for c in target):
            raise ValueError('Invalid FRANKA_PC SSH destination')
        record['ssh_target'] = target
        baseline = None
        if phase == 'failure':
            try:
                baseline = json.loads((session / 'm70q-baseline.json').read_text()).get('remote')
            except (OSError, ValueError, AttributeError):
                pass
        request = json.dumps({'phase': phase, 'baseline': baseline})
        control_path = str(Path(env.get('HOME', str(Path.home()))) / '.ssh/franka-stream-%r@%h:%p')
        command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3',
                   '-o', 'StrictHostKeyChecking=yes', '-o', 'ControlMaster=auto',
                   '-o', 'ControlPath=' + control_path, '-o', 'ControlPersist=120',
                   target, shlex.join(['python3', '-c', REMOTE_SOURCE])]
        result = subprocess.run(command, input=request, capture_output=True, text=True,
                                timeout=5, env=env)
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[:2000] or f'SSH exited {result.returncode}')
        if len(result.stdout) > 1048576:
            raise ValueError('Controller diagnostic response exceeded the size limit')
        remote = json.loads(result.stdout)
        if not isinstance(remote, dict) or remote.get('status') != 'ok' or not isinstance(remote.get('logs'), list):
            raise ValueError('Invalid controller diagnostic response')
        if any(not isinstance(item, dict) or not isinstance(item.get('path'), str)
               or not isinstance(item.get('origin'), str) or not isinstance(item.get('text', ''), str)
               or not isinstance(item.get('appended_text', ''), str)
               for item in remote['logs']):
            raise ValueError('Invalid controller log evidence')
        record.update(status='ok', remote=remote)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        record.update(status='unavailable', error=str(exc))
    record['station_finished_at'] = time.time()
    record['duration_seconds'] = time.monotonic() - record['station_started_monotonic']
    try:
        (session / f'm70q-{phase}.json').write_text(json.dumps(record, indent=2) + '\n')
        if phase == 'failure' and record['status'] == 'ok':
            lines = []
            errors = []
            for item in record['remote']['logs']:
                lines.append(f"--- {item['path']} ({item['origin']}; bytes {item.get('byte_start')}:{item.get('byte_end')}) ---\n")
                lines.append(item.get('text', item.get('read_error', 'No log bytes')) + '\n')
                if item['origin'] == 'baseline_log' and not item.get('shrunk_since_baseline'):
                    source = item.get('appended_text', '')
                    label = 'appended controller log'
                else:
                    source = item.get('text', '')
                    label = f'unattributed excerpt ({Path(item["path"]).name}, {item["origin"]})'
                errors += [(label, line) for line in source.splitlines() if '[ERROR]' in line]
            (session / 'm70q-controller.log').write_text(''.join(lines))
            print(f'[daniel-cups] M70q log evidence: {session / "m70q-controller.log"}; '
                  'may include pre-session context; see m70q-failure.json for file/time provenance', flush=True)
            for label, line in errors[-8:]:
                print(f'[daniel-cups] M70q {label}: {line}', flush=True)
        elif record['status'] != 'ok':
            print(f'[daniel-cups] M70q {phase} log collection unavailable; '
                  f'see {session / ("m70q-" + phase + ".json")}. '
                  'Experiment outcome is unchanged.', flush=True)
    except OSError as exc:
        print(f'[daniel-cups] Could not save M70q diagnostics: {exc}', flush=True)
    return record
