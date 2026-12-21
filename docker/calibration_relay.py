#!/usr/bin/env python3
"""Host-side passive robot-state relay for the station calibration window.

Only SSH, a bounded read-only reader and the requested container are started.
No ROS controller, robot settings, recovery or motion command is issued.
The host and its Linux container share CLOCK_MONOTONIC; timestamps are taken
when bytes arrive at the host, never when buffered data reach the container.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import os
import selectors
import shlex
import subprocess
import sys
import time


MAX_LINE_BYTES = 16384
MAX_PACKET_BYTES = 4096  # <= Linux PIPE_BUF: a write is complete or would block.
MAX_STATE_AGE_S = .2
MAX_PENDING_EVENTS = 32


def make_ssh_command(host, reader, robot_ip, control_path, duration=120):
    """Build a literal-argument SSH command; remote stdin EOF owns cleanup."""
    for label, value in (('SSH host', host), ('reader', reader), ('robot IP', robot_ip),
                         ('ControlPath', control_path)):
        if not isinstance(value, str) or not value or any(c in value for c in '\n\r\x00'):
            raise ValueError(f'Invalid {label}')
    if host.startswith('-') or not reader.startswith('/') or robot_ip.startswith('-'):
        raise ValueError('SSH host/IP must not be options and remote reader must be absolute')
    if not math.isfinite(duration) or not 0 < duration <= 120:
        raise ValueError('Reader duration must be in (0, 120] seconds')
    lock = hashlib.sha256(robot_ip.encode()).hexdigest()[:16]
    # flock prevents overlap after a transport failure. The outer timeout starts
    # before libfranka connects, unlike the reader's own callback deadline.
    # The stdin watcher makes ordinary local shutdown stop the remote group.
    script = r'''
for tool in timeout flock setsid; do
  command -v "$tool" >/dev/null || { echo "Calibration requires remote $tool" >&2; exit 126; }
done
test -x "$1" || { echo "Calibration reader missing or not executable: $1" >&2; exit 127; }
mkdir -p "$HOME/.cache/d405-calibration" || exit 126
exec 9>"$HOME/.cache/d405-calibration/reader-$5.lock" || exit 126
flock -n -E 75 9 || { echo "Calibration reader is already active; waiting for its release" >&2; exit 75; }
exec 8<&0
setsid timeout --signal=TERM --kill-after=2s "$4" "$1" "$2" "$3" &
reader_pid=$!
cat <&8 >/dev/null &
watcher_pid=$!
cleanup() {
  trap - EXIT HUP INT TERM
  kill -TERM -- "-$reader_pid" "$reader_pid" "$watcher_pid" 2>/dev/null || true
  wait "$reader_pid" 2>/dev/null || true
  wait "$watcher_pid" 2>/dev/null || true
}
trap cleanup EXIT HUP INT TERM
wait -n "$reader_pid" "$watcher_pid"
result=$?
exit "$result"
'''
    remote = 'exec bash -c ' + shlex.quote(script) + ' -- ' + shlex.join(
        [reader, robot_ip, str(duration), str(duration + 3) + 's', lock])
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3',
            '-o', 'ServerAliveInterval=1', '-o', 'ServerAliveCountMax=3',
            '-o', 'ControlMaster=no', '-o', 'ControlPath=' + control_path,
            '--', host, remote]


class EventBuffer:
    """Bounded, atomic JSONL queue; any dropped states start a new epoch."""

    def __init__(self, clock=time.monotonic, max_events=MAX_PENDING_EVENTS):
        self.clock = clock
        self.max_events = max_events
        self.events = deque()
        self.epoch = 0
        self.connected = False

    def connection(self, state, message, *, new_epoch=False):
        if new_epoch:
            self.epoch += 1
            self.events.clear()
        self.connected = state == 'connected'
        self.events.append(dict(type='connection', epoch=self.epoch, state=state,
                                message=str(message)[:250], received_monotonic_s=self.clock()))

    def _reset_backlog(self):
        self.connection('connected' if self.connected else 'disconnected',
                        'State backlog discarded; waiting for new stable history', new_epoch=True)

    def discard_stale(self):
        now = self.clock()
        if any(e['type'] == 'state' and now - e['received_monotonic_s'] > MAX_STATE_AGE_S
               for e in self.events):
            self._reset_backlog()

    def state(self, payload, received):
        self.discard_stale()
        if len(self.events) >= self.max_events:
            self._reset_backlog()
        if not self.connected:
            self.connection('connected', 'Receiving measured robot state')
        event = dict(type='state', epoch=self.epoch, received_monotonic_s=received, payload=payload)
        if len(self.encode(event)) > MAX_PACKET_BYTES:
            raise ValueError('Robot state envelope exceeds the atomic relay packet limit')
        self.events.append(event)

    @staticmethod
    def encode(event):
        return (json.dumps(event, separators=(',', ':'), allow_nan=False) + '\n').encode()

    def flush(self, descriptor):
        self.discard_stale()
        while self.events:
            packet = self.encode(self.events[0])
            try:
                written = os.write(descriptor, packet)
            except BlockingIOError:
                return
            if written != len(packet):
                raise RuntimeError('Relay sink did not provide atomic pipe writes')
            self.events.popleft()


def stop_process(process):
    """Close the SSH stdin lease, then reap a bounded local subprocess."""
    if process is None:
        return
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    if process.poll() is None:
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
    for stream in (process.stdout, process.stderr):
        if stream is not None:
            stream.close()


def fatal_reader_error(returncode, stderr):
    text = stderr.lower()
    return (returncode in (126, 127) or any(s in text for s in (
        'permission denied', 'host key verification failed', 'remote host identification has changed',
        'calibration reader missing', 'calibration requires remote', 'command not found')))


def run_session(container_command, reader_command, *, env=None, retry_delay=1.,
                reader_wall_timeout=128., idle_timeout=1.):
    """Keep preview alive through reader restarts; Q/Esc exits the container.

    Fatal setup errors are displayed while the preview remains available. They
    are not retried indefinitely; the operator exits and repairs SSH/reader.
    """
    sink = source = None
    selector = selectors.DefaultSelector()
    events = EventBuffer()
    retry_at = time.monotonic()
    started = last_state = None
    stderr_tail = deque(maxlen=20)
    buffers = {}
    fatal = False
    outcome = 2

    def detach_reader(reason=None):
        nonlocal source, retry_at
        if source is not None:
            for stream in (source.stdout, source.stderr):
                try:
                    selector.unregister(stream)
                except (KeyError, ValueError):
                    pass
            stop_process(source)
            source = None
        buffers.clear()
        if reason is not None:
            events.connection('disconnected', reason, new_epoch=True)
        retry_at = time.monotonic() + retry_delay

    try:
        sink = subprocess.Popen(container_command, stdin=subprocess.PIPE, env=env, bufsize=0)
        os.set_blocking(sink.stdin.fileno(), False)
        while sink.poll() is None:
            now = time.monotonic()
            if source is None and not fatal and now >= retry_at:
                events.connection('connecting', 'Waiting for FCI / read-only robot state', new_epoch=True)
                stderr_tail.clear()
                source = subprocess.Popen(reader_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, env=env, bufsize=0)
                for label, stream in (('stdout', source.stdout), ('stderr', source.stderr)):
                    os.set_blocking(stream.fileno(), False)
                    selector.register(stream, selectors.EVENT_READ, label)
                    buffers[label] = bytearray()
                started, last_state = now, None
            for key, _ in selector.select(timeout=.02):
                chunk = os.read(key.fd, 65536)
                label = key.data
                if not chunk:
                    selector.unregister(key.fileobj)
                    if buffers[label]:
                        if label == 'stderr':
                            stderr_tail.append(buffers[label].decode(errors='replace')[:1000])
                        else:
                            stderr_tail.append('Reader ended with an incomplete JSON state')
                        buffers[label].clear()
                    continue
                # All lines in a received batch share the earliest host receipt.
                received = time.monotonic()
                buffers[label].extend(chunk)
                if len(buffers[label]) > MAX_LINE_BYTES and b'\n' not in buffers[label]:
                    detach_reader('Oversized reader line; state history cleared')
                    break
                while b'\n' in buffers[label]:
                    raw, _, remaining = buffers[label].partition(b'\n')
                    buffers[label] = bytearray(remaining)
                    if label == 'stderr':
                        stderr_tail.append(raw.decode(errors='replace')[:1000])
                    else:
                        try:
                            if len(raw) > MAX_LINE_BYTES:
                                raise ValueError('Oversized robot state line')
                            payload = json.loads(raw)
                            if not isinstance(payload, dict):
                                raise ValueError('Robot state must be a JSON object')
                            events.state(payload, received)
                            if last_state is None:
                                print('[daniel-calibrate] Robot state stream connected; '
                                      'waiting for Idle and a new stable capture window.', flush=True)
                            last_state = received
                        except (ValueError, TypeError) as exc:
                            detach_reader('Invalid robot state: ' + str(exc))
                            break
                if source is None:
                    break
            if source is not None:
                code = source.poll()
                # Wait until both pipes drain before classifying its final error.
                if code is not None and not selector.get_map():
                    error = '\n'.join(stderr_tail)
                    fatal = fatal_reader_error(code, error)
                    reason = error or f'Reader ended (exit {code}); reconnecting'
                    detach_reader()
                    events.connection('error' if fatal else 'disconnected', reason, new_epoch=True)
                    print('[daniel-calibrate] ' + reason, file=sys.stderr, flush=True)
                    if fatal:
                        print('[daniel-calibrate] Repair host SSH login / remote reader, then restart calibration.',
                              file=sys.stderr, flush=True)
                elif (time.monotonic() - started > reader_wall_timeout or
                      (last_state is not None and time.monotonic() - last_state > idle_timeout)):
                    detach_reader('Reader timeout; reconnecting with empty state history')
            try:
                events.flush(sink.stdin.fileno())
            except BrokenPipeError:
                break
        outcome = sink.wait(timeout=3)
        if fatal and outcome == 0:
            outcome = 2
    except KeyboardInterrupt:
        outcome = 130
    finally:
        detach_reader()
        selector.close()
        stop_process(sink)
    return outcome
