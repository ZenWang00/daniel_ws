#!/usr/bin/env python3
"""Daniel's local station launcher. doctor is read-only; no remote deployment."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import ipaddress
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
from uuid import uuid4
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONTAINER_ROOT = Path('/workspace/daniel_ws')
SERVICES = ('runtime', 'vision', 'offline', 'grasp')
KEYS = {
    'DANIEL_GPU_ID', 'ROS_DOMAIN_ID', 'ROBOT_IP', 'DANIEL_RT_CPUS',
    'DANIEL_WORKER_CPUS', 'DANIEL_RUNTIME_CPUS', 'DANIEL_VISION_CPUS',
    'DANIEL_RUNTIME_MEMORY', 'DANIEL_VISION_MEMORY', 'DANIEL_D405_SERIAL',
    'DANIEL_XBOX_DEVICE', 'DANIEL_ROBOT_SYSTEM_VERSION', 'DANIEL_CACHE_DIR',
    'DANIEL_ROBOT_PC_IP',
}


def read_config(path: Path) -> dict[str, str]:
    """A small data-only .env subset: KEY=value; never source shell code."""
    result = {}
    if not path.exists():
        return result
    for number, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, separator, value = line.partition('=')
        if not separator or key.strip() not in KEYS:
            raise ValueError(f'{path}:{number}: unknown setting (see .env.example)')
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        result[key.strip()] = value
    return result


def cpu_set(value: str) -> set[int]:
    result = set()
    if not value:
        return result
    for part in value.split(','):
        bounds = part.split('-')
        if len(bounds) not in (1, 2) or any(not b.isdecimal() for b in bounds):
            raise ValueError('CPU sets must contain numbers/ranges, for example 0-3,8')
        first, last = int(bounds[0]), int(bounds[-1])
        if last < first or last > 65535:
            raise ValueError('Invalid CPU range')
        result.update(range(first, last + 1))
    return result


def make_environment(config: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env.update({k: v for k, v in config.items() if k not in os.environ})
    env['DANIEL_WORKSPACE'] = str(ROOT)
    env['HOST_UID'], env['HOST_GID'] = str(os.getuid()), str(os.getgid())
    env.setdefault('DANIEL_GPU_ID', '0')
    env.setdefault('ROS_DOMAIN_ID', '77')
    env.setdefault('ROBOT_IP', '172.16.0.2')
    env.setdefault('DANIEL_ROBOT_PC_IP', '192.168.50.1')
    env.setdefault('DANIEL_XBOX_DEVICE', 'auto')
    env.setdefault('DANIEL_CACHE_DIR', str(ROOT / 'tmp/daniel-station/cache'))
    env['DANIEL_CACHE_DIR'] = str(Path(env['DANIEL_CACHE_DIR']).expanduser().resolve())
    available = set(os.sched_getaffinity(0))
    realtime = cpu_set(env.get('DANIEL_RT_CPUS', ''))
    workers = cpu_set(env.get('DANIEL_WORKER_CPUS', '')) or available - realtime
    if not workers or not (workers | realtime) <= available:
        raise ValueError('Configured CPUs are unavailable or leave no worker cores')
    if workers & realtime:
        raise ValueError('DANIEL_WORKER_CPUS must not overlap DANIEL_RT_CPUS')
    env['DANIEL_WORKER_CPUS'] = ','.join(map(str, sorted(workers)))
    return env


def query(argv: list[str], env=None, timeout=8) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout if p.returncode == 0 else p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)


def read_text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ''


def robot_pc_route(env: dict) -> dict[str, str]:
    """Resolve the local client interface without contacting the robot PC."""
    target = str(ipaddress.IPv4Address(env['DANIEL_ROBOT_PC_IP']))
    rc, output = query(['ip', '-j', '-4', 'route', 'get', target], env)
    if rc:
        raise ValueError(f'Cannot inspect route to robot PC {target}: {output}')
    try:
        routes = json.loads(output)
        route = routes[0]
        source = str(ipaddress.IPv4Address(route.get('prefsrc') or route.get('src')))
        device = route['dev']
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError(f'No usable IPv4 interface towards robot PC {target}: {output}') from exc
    if (route.get('gateway') or route.get('nexthops') or 'linkdown' in route.get('flags', []) or
            route.get('type', 'unicast') != 'unicast' or not device or device == 'lo' or
            source == target or ipaddress.IPv4Address(source).is_loopback):
        raise ValueError(
            f'Robot PC {target} needs a direct local network route for this client profile; '
            f'found dev={device}, source={source}, gateway={route.get("gateway", "none")}. '
            'Configure the station adapter connected to the robot PC first.')
    return {'robot_pc': target, 'source': source, 'device': device}


def write_client_profile(env: dict, route: dict) -> str:
    """Mirror franka_stream/setup.bash's UDP interface binding in the cache mount."""
    source = str(ipaddress.IPv4Address(route['source']))
    root = ET.Element('profiles', xmlns='http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles')
    descriptor = ET.SubElement(ET.SubElement(root, 'transport_descriptors'), 'transport_descriptor')
    ET.SubElement(descriptor, 'transport_id').text = 'daniel_robot_link'
    ET.SubElement(descriptor, 'type').text = 'UDPv4'
    ET.SubElement(ET.SubElement(descriptor, 'interfaceWhiteList'), 'address').text = source
    participant = ET.SubElement(root, 'participant', profile_name='daniel_robot_link',
                                is_default_profile='true')
    rtps = ET.SubElement(participant, 'rtps')
    ET.SubElement(ET.SubElement(rtps, 'userTransports'), 'transport_id').text = 'daniel_robot_link'
    ET.SubElement(rtps, 'useBuiltinTransports').text = 'false'
    relative = Path('franka_stream') / f'fastdds-client-{source}.xml'
    path = Path(env['DANIEL_CACHE_DIR']) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            ET.ElementTree(root).write(stream, encoding='utf-8', xml_declaration=True)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(Path('/home/daniel/.cache') / relative)


def discover_d405(serial='', sysroot=Path('/sys/bus/usb/devices')) -> list[dict]:
    found = []
    for path in sorted(sysroot.glob('*')):
        product = read_text(path / 'product')
        vendor = read_text(path / 'idVendor').lower()
        product_id = read_text(path / 'idProduct').lower()
        if (vendor, product_id) != ('8086', '0b5b'):
            continue
        actual_serial = read_text(path / 'serial')
        if serial and actual_serial != serial:
            continue
        bus, device = read_text(path / 'busnum'), read_text(path / 'devnum')
        if bus.isdecimal() and device.isdecimal():
            found.append({'product': product, 'serial': actual_serial,
                          'device': f'/dev/bus/usb/{int(bus):03}/{int(device):03}'})
    return found


def decode_input_bitmap(value: str, word_bits: int | None = None) -> int:
    """Linux sysfs emits unpadded unsigned-long words, highest word first."""
    word_bits = struct.calcsize('L') * 8 if word_bits is None else word_bits
    words = value.split()
    if word_bits not in (32, 64) or not words:
        raise ValueError('Missing or invalid input capability bitmap')
    result = 0
    for word in words:
        if any(c not in '0123456789abcdefABCDEF' for c in word):
            raise ValueError('Invalid input capability bitmap')
        number = int(word, 16)
        if number >= (1 << word_bits):
            raise ValueError('Input capability word exceeds native word size')
        result = (result << word_bits) | number
    return result


def discover_gamepads(sysroot=Path('/sys/class/input')) -> list[dict]:
    """Inspect joydev capabilities without opening input devices or needing root."""
    found = []
    paths = sorted((p for p in sysroot.glob('js*') if p.name[2:].isdecimal()),
                   key=lambda p: int(p.name[2:]))
    for path in paths:
        device = path / 'device'
        name = read_text(device / 'name') or 'Unknown input device'
        try:
            axes = decode_input_bitmap(read_text(device / 'capabilities/abs'))
            buttons = decode_input_bitmap(read_text(device / 'capabilities/key'))
            # Same Linux event codes required by franka_stream/xbox_input.py.
            missing = [label for label, bits, code in (
                ('ABS_X', axes, 0x00), ('ABS_Y', axes, 0x01),
                ('ABS_RY', axes, 0x04), ('LB (BTN_TL)', buttons, 0x136),
            ) if not bits & (1 << code)]
            compatible = not missing
            detail = 'Required stick axes and LB present' if compatible else 'Missing ' + ', '.join(missing)
        except ValueError as exc:
            compatible, detail = False, str(exc)
        found.append(dict(device=f'/dev/input/{path.name}', name=name,
                          compatible=compatible, detail=detail))
    return found


def select_gamepad(setting: str, gamepads: list[dict]) -> dict:
    eligible = [pad for pad in gamepads if pad['compatible']]
    if setting == 'auto':
        if len(eligible) == 1:
            return eligible[0]
        reason = f'Expected exactly one compatible gamepad; found {len(eligible)}.'
    else:
        device = str(Path(setting).expanduser().resolve())
        selected = next((pad for pad in gamepads if pad['device'] == device), None)
        if selected and selected['compatible']:
            return selected
        reason = f'DANIEL_XBOX_DEVICE={setting} is not a compatible gamepad.'
    details = '\n'.join(f'  {pad["device"]}: {pad["name"]} — {pad["detail"]}' for pad in gamepads)
    hint = ('Use DANIEL_XBOX_DEVICE=auto to select the compatible gamepad.' if len(eligible) == 1 else
            'Set DANIEL_XBOX_DEVICE to the intended compatible /dev/input/jsN path.' if eligible else
            'Connect/pair the Xbox controller to the station and check that Linux exposes a joystick node.')
    raise ValueError(f'{reason}\n{details or "  No /dev/input/jsN devices found."}\n{hint}')


def doctor(env: dict, mode: str) -> dict:
    checks = []

    def check(name, ok, detail, required=True):
        checks.append(dict(name=name, ok=bool(ok), required=required, detail=detail))

    check('native_linux_x86_64', platform.system() == 'Linux' and
          platform.machine() in ('x86_64', 'amd64'), platform.platform())
    rc, version = query(['docker', 'compose', 'version', '--short'], env)
    check('compose', rc == 0, version)
    rc, info = query(['docker', 'info', '--format', '{{json .}}'], env)
    try:
        details = json.loads(info) if rc == 0 else {}
    except json.JSONDecodeError:
        details = {}
    check('docker_engine', rc == 0 and details.get('OSType') == 'linux',
          {k: details.get(k) for k in ('ServerVersion', 'OSType', 'CgroupVersion',
                                       'SecurityOptions')} if details else info)
    rc, endpoint = query(['docker', 'context', 'inspect', '--format',
                          '{{json .Endpoints.docker.Host}}'], env)
    endpoint = env.get('DOCKER_HOST') or endpoint.strip('"')
    check('local_engine', rc == 0 and endpoint.startswith('unix://'), endpoint)
    if mode == 'client':
        try:
            check('robot_pc_route', True, robot_pc_route(env))
        except ValueError as exc:
            check('robot_pc_route', False, str(exc))
        check('peer_not_tested', False,
              'Routing only: this check does not contact the robot PC or test SSH/ROS 2. '
              'The existing robot PC runs the real-time controller.', False)
    if mode == 'vision':
        rc, gpu = query(['nvidia-smi', '-i', env['DANIEL_GPU_ID'],
                         '--query-gpu=name,memory.total,driver_version,uuid',
                         '--format=csv,noheader,nounits'], env)
        check('selected_gpu', rc == 0, list(csv.reader(gpu.splitlines())) if rc == 0 else gpu)
        check('gpu_container_runtime', 'nvidia' in details.get('Runtimes', {}),
              'NVIDIA runtime registration; verify with the CUDA smoke check as well')
    if mode == 'control':
        check('preempt_rt', read_text(Path('/sys/kernel/realtime')) == '1',
              f'kernel={platform.release()}, /sys/kernel/realtime='
              f'{read_text(Path("/sys/kernel/realtime")) or "missing"}')
        rootless = any('rootless' in x for x in details.get('SecurityOptions', []))
        check('rootful_engine', details and not rootless,
              'Real-time host scheduling requires a compatible rootful engine configuration')
        check('realtime_cpus', bool(env.get('DANIEL_RT_CPUS')),
              env.get('DANIEL_RT_CPUS') or 'Set CPU IDs after inspecting P/E-core topology')
        check('robot_version_record', bool(env.get('DANIEL_ROBOT_SYSTEM_VERSION')),
              env.get('DANIEL_ROBOT_SYSTEM_VERSION') or
              'Record the actual robot system version and check source-stack compatibility')
        check('timing_not_validated', False,
              'These configuration checks do not validate real robot timing or motion', False)
    return {'mode': mode, 'kernel': platform.release(),
            'worker_cpus': env['DANIEL_WORKER_CPUS'],
            'd405': discover_d405(env.get('DANIEL_D405_SERIAL', '')),
            'checks': checks,
            'passed': all(c['ok'] for c in checks if c['required'])}


def compose_prefix(env, devices=False, gui=False, *, camera_only=False) -> list[str]:
    command = ['docker', 'compose', '--project-directory', str(ROOT),
               '--env-file', '/dev/null', '-f', str(ROOT / 'compose.yaml')]
    if devices or camera_only:
        cameras = discover_d405(env.get('DANIEL_D405_SERIAL', ''))
        if len(cameras) != 1:
            raise ValueError(f'Expected exactly one selected D405; found {len(cameras)}')
        camera = Path(cameras[0]['device'])
    if devices:
        gamepad = select_gamepad(env.get('DANIEL_XBOX_DEVICE', 'auto'), discover_gamepads())
        joystick = Path(gamepad['device'])
        for device in (camera, joystick):
            if not device.exists() or not stat.S_ISCHR(device.stat().st_mode):
                raise ValueError(f'Device is absent or not a character device: {device}')
        env.update(DANIEL_D405_DEVICE=str(camera), DANIEL_XBOX_DEVICE=str(joystick),
                   DANIEL_USB_GID=str(camera.stat().st_gid),
                   DANIEL_INPUT_GID=str(joystick.stat().st_gid))
        print(f'[daniel-devices] {gamepad["name"]}: {joystick} -> container /dev/input/js0',
              file=sys.stderr, flush=True)
        command += ['-f', str(HERE / 'compose.devices.yaml')]
    elif camera_only:
        if not camera.exists() or not stat.S_ISCHR(camera.stat().st_mode):
            raise ValueError(f'Device is absent or not a character device: {camera}')
        env.update(DANIEL_D405_DEVICE=str(camera), DANIEL_USB_GID=str(camera.stat().st_gid),
                   DANIEL_D405_SERIAL=cameras[0]['serial'])
        print(f'[daniel-camera] USB node {camera}; USB serial {cameras[0]["serial"]}',
              file=sys.stderr, flush=True)
        command += ['-f', str(HERE / 'compose.camera.yaml')]
    if gui:
        display = env.get('DISPLAY', '')
        if not display or not shutil.which('xauth'):
            raise ValueError('GUI requires the station X11 DISPLAY and host xauth command')
        # Only copy this display cookie, never xhost + or the entire host Xauthority.
        result = subprocess.run(['xauth', 'nlist', display], capture_output=True, env=env)
        if result.returncode or not result.stdout.strip():
            raise ValueError('Cannot read the current display Xauthority cookie')
        path = ROOT / 'tmp/daniel-station/xauthority'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'')
        path.chmod(0o600)
        cookies = b'\n'.join(b'ffff' + line[4:] for line in result.stdout.splitlines()) + b'\n'
        subprocess.run(['xauth', '-f', str(path), 'nmerge', '-'], input=cookies,
                       stdout=subprocess.DEVNULL, check=True, env=env)
        env['DANIEL_XAUTH_FILE'] = str(path)
        command += ['-f', str(HERE / 'compose.gui.yaml')]
    return command


def container_path(path: str) -> str:
    resolved = (ROOT / path).resolve()
    try:
        return str(CONTAINER_ROOT / resolved.relative_to(ROOT))
    except ValueError as exc:
        raise ValueError('Input paths must be inside the mounted thesis workspace') from exc


def setup_cups(env, *, check=False):
    """Model preparation has no device mounts and cannot contact the robot."""
    Path(env['DANIEL_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
    command = compose_prefix(env) + [
        'run', '--rm', '--no-deps', '-T', 'vision', 'python',
        str(CONTAINER_ROOT / 'docker/setup_cups_models.py')]
    if check:
        command.append('--check')
    subprocess.run(command, env=env, check=True)


def run_calibrate(args, env):
    """Camera UI in runtime; only the host opens the passive SSH state stream."""
    if args.solve_only:
        if args.output:
            raise ValueError('--output cannot be combined with --solve-only')
        session = (ROOT / args.solve_only).resolve()
        mounted_session = container_path(str(session))
        if not (session / 'session.json').is_file():
            raise ValueError('--solve-only requires an existing calibration session.json')
        Path(env['DANIEL_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
        return subprocess.call(compose_prefix(env) + [
            'run', '--rm', '--no-deps', '-T', 'runtime', 'python',
            str(CONTAINER_ROOT / 'camera_calibration/solve_provisional_session.py'),
            '--session', mounted_session], env=env)
    if args.marker_id < 0 or not math.isfinite(args.marker_size_m) or args.marker_size_m <= 0:
        raise ValueError('Marker ID must be nonnegative and marker size must be finite and positive')
    if not args.dictionary.startswith('DICT_'):
        raise ValueError('Use an OpenCV ArUco DICT_ dictionary name')
    if not shutil.which('ssh'):
        raise ValueError('Calibration needs the host OpenSSH client (ssh)')
    # USB iSerial and the SDK's optical serial are separate identifiers. Only
    # the USB selector chooses a host node; never feed it to enable_device().
    if args.usb_serial:
        env['DANIEL_D405_SERIAL'] = args.usb_serial
    session = (ROOT / (args.output or ('tmp/d405-calibration/' +
               datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')))).resolve()
    mounted_session = container_path(str(session))
    if session.exists():
        raise ValueError('Calibration output already exists; use a new session directory')
    spec = importlib.util.spec_from_file_location('calibration_relay', HERE / 'calibration_relay.py')
    relay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relay)
    ssh_command = relay.make_ssh_command(
        args.ssh_host or 'franka@' + env['DANIEL_ROBOT_PC_IP'],
        args.remote_reader, args.robot_ip or env['ROBOT_IP'], args.ssh_control_path)
    prefix = compose_prefix(env, gui=True, camera_only=True)
    Path(env['DANIEL_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
    name = 'daniel-calibrate-' + uuid4().hex[:12]
    command = prefix + ['run', '--rm', '--no-deps', '-T', '-i', '--name', name,
                        'runtime', 'python', str(CONTAINER_ROOT / 'camera_calibration/live_calibrate.py'),
                        '--robot-source', 'stdin', '--output', mounted_session,
                        '--dictionary', args.dictionary,
                        '--marker-id', str(args.marker_id), '--marker-size-m', str(args.marker_size_m)]
    if args.serial:
        command += ['--serial', args.serial]
    print(f'[daniel-calibrate] Passive state reads only; session: {session}', flush=True)
    try:
        return relay.run_session(command, ssh_command, env=env)
    finally:
        try:
            subprocess.run(['docker', 'rm', '-f', name], env=env, timeout=8,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            pass
        print(f'[daniel-calibrate] Calibration output (when solved): {session / "calibration.json"}', flush=True)


def capture_cups_controller_logs(session, env, phase):
    """Optional host-side evidence; collection must not replace the experiment result."""
    try:
        spec = importlib.util.spec_from_file_location('cups_diagnostics', HERE / 'cups_diagnostics.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.capture(session, env, phase)
    except Exception as exc:
        print(f'[daniel-cups] M70q {phase} diagnostics unavailable: {exc}', flush=True)
        return None


def run_cups(args, env):
    """Own this session's containers, while keeping ROS and GPU processes separate."""
    stick_speed = float(getattr(args, 'stick_speed', .01))
    if not math.isfinite(stick_speed) or not 0 < stick_speed <= .14:
        raise ValueError('--stick-speed must be finite and greater than 0, up to 0.14 m/s')
    insertion_speed = getattr(args, 'insertion_speed', None)
    insertion_speed = stick_speed if insertion_speed is None else float(insertion_speed)
    if (getattr(args, 'insert', False) or bool(getattr(args, 'task', None))) and (not math.isfinite(insertion_speed) or not 0 < insertion_speed <= .14):
        raise ValueError('--insertion-speed must be in (0, .14] m/s')
    keypoint_min_z = getattr(args, 'keypoint_min_z', None)
    if keypoint_min_z is not None and not math.isfinite(keypoint_min_z):
        raise ValueError('--keypoint-min-z must be a finite height in metres')
    insertion_geometry = getattr(args, 'insertion_geometry', None)
    if insertion_geometry:
        if not (getattr(args, 'insert', False) or bool(getattr(args, 'task', None))):
            raise ValueError('--insertion-geometry requires --insert or --task')
        insertion_geometry = container_path(insertion_geometry)
        if not (ROOT / args.insertion_geometry).resolve().is_file():
            raise ValueError('Insertion geometry JSON does not exist inside the workspace')
    calibration = container_path(args.calibration)
    if not (ROOT / args.calibration).resolve().is_file():
        raise ValueError('Calibration file does not exist; place the existing calibration inside this workspace')
    api_config = None
    if args.api_config:
        api_config = container_path(args.api_config)
        if not (ROOT / args.api_config).resolve().is_file():
            raise ValueError('The local API configuration file does not exist')
    route = robot_pc_route(env)
    # Resolve actual devices and GUI before starting expensive inference workers.
    runtime_prefix = compose_prefix(env, devices=True, gui=not (args.headless or args.check))
    worker_prefix = compose_prefix(env)
    setup_cups(env, check=args.check)
    profile = write_client_profile(env, route)
    session_root = ROOT / 'tmp/cups'
    session_root.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix='session-', dir=session_root))
    session.chmod(0o700)
    mounted_session = container_path(str(session))
    token = uuid4().hex[:12]
    names = []
    processes = []
    logs = []
    runtime = None
    outcome = None
    print(f'[daniel-cups] {"LIVE (direct stick; A confirms capture; LB not required)" if args.live else "CHECK" if args.check else "PREVIEW"}; joystick target progression={stick_speed:g} m/s; logs: {session}', flush=True)
    try:
        if args.live:
            capture_cups_controller_logs(session, env, 'baseline')
        for service in ('vision', 'grasp'):
            name = f'daniel-cups-{token}-{service}'
            names.append(name)
            log = (session / f'{service}.container.log').open('wb')
            logs.append(log)
            command = worker_prefix + ['run', '--rm', '--no-deps', '-T', '--name', name,
                                       service, 'python', '-m', f'cups.{service}_worker',
                                       '--session', mounted_session]
            processes.append(subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT))
        name = f'daniel-cups-{token}-runtime'
        names.append(name)
        command = runtime_prefix + ['run', '--rm', '--no-deps', '-T', '--name', name,
                                    '-e', 'FASTRTPS_DEFAULT_PROFILES_FILE=' + profile,
                                    '-e', 'FASTDDS_DEFAULT_PROFILES_FILE=' + profile]
        # Forward selected names, never secret values in the command or logs.
        for key in ('OPENAI_API_KEY', 'OPENAI_BASE_URL', 'CUPS_MODEL', 'MASK_SELECTION_MODEL'):
            if env.get(key):
                command += ['-e', key]
        command += ['runtime', 'python', '-m', 'cups.run', '--session', mounted_session,
                    '--calibration', calibration, '--stick-speed', str(stick_speed)]
        if (getattr(args, 'insert', False) or bool(getattr(args, 'task', None))):
            command += ['--insert', '--insertion-speed', str(insertion_speed)]
            if insertion_geometry:
                command += ['--insertion-geometry', insertion_geometry]
        if getattr(args, 'task', None):
            command += ['--task', args.task]
        if api_config:
            command += ['--api-config', api_config]
        for option in ('bounds_min', 'bounds_max'):
            if getattr(args, option, None) is not None:
                command += ['--' + option.replace('_', '-'), *map(str, getattr(args, option))]
        if keypoint_min_z is not None:
            # '=' keeps argparse from reading a negative height as another option.
            command.append(f'--keypoint-min-z={keypoint_min_z}')
        for flag in ('live', 'check', 'headless'):
            if getattr(args, flag):
                command.append('--' + flag)
        runtime = subprocess.Popen(command, env=env)
        processes.append(runtime)
        while True:
            try:
                outcome = runtime.wait(timeout=.25)
                return outcome
            except subprocess.TimeoutExpired:
                # Runtime publishes this only after closing the robot and devices.
                # Workers may observe it before the runtime process has fully exited.
                if (session / 'stop').exists():
                    continue
                for service, worker in zip(('vision', 'grasp'), processes[:2]):
                    if worker.poll() is not None:
                        raise ValueError(f'{service} worker exited; see {session / (service + ".container.log")}')
    except KeyboardInterrupt:
        outcome = 130
        return 130
    finally:
        # Stop only containers created by this invocation, even after partial startup.
        for name in reversed(names):
            try:
                subprocess.run(['docker', 'stop', '--time', '8', name], env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=12)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for process in processes:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for name in reversed(names):
            try:
                subprocess.run(['docker', 'rm', '-f', name], env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for log in logs:
            log.close()
        # Only after all session containers are stopped: SSH cannot stall control.
        # An ordinary user interrupt is not reported as a controller failure.
        if args.live and (outcome not in (0, 130) or (session / 'fault.json').exists()):
            capture_cups_controller_logs(session, env, 'failure')


def validate_build_inputs(services) -> None:
    """Check the simple, local COPY form used by this project's Dockerfiles."""
    missing = set()
    if not (ROOT / 'compose.yaml').is_file():
        missing.add('compose.yaml')
    for service in services:
        name = f'docker/Dockerfile.{service}'
        dockerfile = ROOT / name
        if not dockerfile.is_file():
            missing.add(name)
            continue
        for number, line in enumerate(dockerfile.read_text().splitlines(), 1):
            instruction, _, arguments = line.strip().partition(' ')
            if instruction.upper() != 'COPY':
                continue
            if arguments.startswith(('[', '--')) or arguments.endswith('\\'):
                raise ValueError(f'{name}:{number}: unsupported COPY form in build input check')
            words = shlex.split(arguments)
            if len(words) < 2 or any('$' in word or any(c in word for c in '*?[') for word in words[:-1]):
                raise ValueError(f'{name}:{number}: unsupported COPY form in build input check')
            for source in words[:-1]:
                path = ROOT / source
                if not (path.is_dir() if source.endswith('/') else path.is_file()):
                    missing.add(source)
    if missing:
        lines = [f'Build inputs are missing from {ROOT}:']
        for name in sorted(missing):
            hint = ' (.txt suffix found; restore the original filename)' if (ROOT / (name + '.txt')).is_file() else ''
            lines.append(f'  - {name}{hint}')
        if any((ROOT / 'daniel_ws' / name).exists() for name in missing):
            lines.append(f'Source files were found one level too deep under {ROOT / "daniel_ws"}.')
        lines.append(f'Restore the complete repository in {ROOT}, so docker/ and the project source directories are siblings. Use git status to identify missing tracked files and git restore --source=HEAD -- <path> to recover them. Copying only docker/ and compose.yaml is insufficient.')
        raise ValueError('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=HERE / '.env')
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('doctor', help='Read-only host inspection; never contacts the robot')
    p.add_argument('--mode', choices=('runtime', 'vision', 'client', 'control'), default='runtime')
    p.add_argument('--json', action='store_true')
    sub.add_parser('gamepads', help='List host joystick names and required axes/LB; no Docker or robot access')
    p = sub.add_parser('build', help='Build images only; no devices or robot connection')
    p.add_argument('services', nargs='*', choices=SERVICES)
    sub.add_parser('config', help='Render the base Compose configuration')
    sub.add_parser('setup-cups', help='Download and verify fixed cup-model weights; no devices or robot access')
    p = sub.add_parser('calibrate', help='Interactive D405 calibration with passive M70q state reads; no motion commands')
    p.add_argument('--solve-only', metavar='SESSION', help='Recompute a saved session without camera, GUI, SSH or robot access')
    p.add_argument('--output', help='New session directory inside the workspace; default: tmp/d405-calibration/<UTC>')
    p.add_argument('--serial', help='Optional RealSense SDK serial; default: SDK selects the mapped D405')
    p.add_argument('--usb-serial', help='Host USB serial for device mapping; default: DANIEL_D405_SERIAL or the only D405')
    p.add_argument('--dictionary', default='DICT_6X6_50')
    p.add_argument('--marker-id', type=int, default=2)
    p.add_argument('--marker-size-m', type=float, default=.040)
    p.add_argument('--ssh-host', help='Default: franka@DANIEL_ROBOT_PC_IP')
    p.add_argument('--remote-reader', default='/tmp/d405-calibration/robot_state_reader')
    p.add_argument('--robot-ip', help='Robot address as seen by M70q; default: ROBOT_IP')
    p.add_argument('--ssh-control-path', default=str(Path.home() / '.ssh/franka-stream-%r@%h:%p'))
    p = sub.add_parser('cups', help='Original cup experiment on D405/Franka; preview by default')
    p.add_argument('--calibration', required=True, help='Existing calibration JSON inside the workspace')
    p.add_argument('--api-config', help='Local API configuration file inside the workspace')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true', help='Enable direct joystick control and A-confirmed capture; LB is not required')
    mode.add_argument('--check', action='store_true', help='Read-only device/model/ROS interface checks')
    p.add_argument('--headless', action='store_true', help='Disable the X11 window')
    p.add_argument('--insert', action='store_true', help='Enable VLM stage planning for the default tube-into-cup task')
    p.add_argument('--task', help='Task instruction; VLM chooses supported pick/insert stages')
    p.add_argument('--insertion-speed', type=float, help='Insertion cursor speed; defaults to --stick-speed')
    p.add_argument('--insertion-geometry', help='Optional measured geometry JSON in workspace; default uses observed RGB-D keypoints')
    p.add_argument('--stick-speed', type=float, default=.01, metavar='MPS',
                   help='Joystick target progression in m/s (0 < MPS <= 0.14; default: 0.01); not a physical speed limit')
    p.add_argument('--bounds-min', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                   help='Minimum commanded workspace corner in Franka base metres')
    p.add_argument('--bounds-max', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                   help='Maximum commanded workspace corner in Franka base metres')
    p.add_argument('--keypoint-min-z', type=float, metavar='M',
                   help='Lowest base Z for keypoint candidates (default: -0.03 m); does not lower commanded poses')
    p = sub.add_parser('run', help='Run a command or shell in one selected environment')
    p.add_argument('--devices', action='store_true', help='D405 and Xbox for runtime only')
    p.add_argument('--gui', action='store_true', help='Station X11 for runtime only')
    p.add_argument('service', choices=SERVICES)
    p.add_argument('command', nargs=argparse.REMAINDER)
    p = sub.add_parser('client', help='Run a ROS client in runtime; the existing robot PC controls Franka')
    p.add_argument('--devices', action='store_true', help='Map the local D405 and Xbox')
    p.add_argument('--gui', action='store_true', help='Use the station X11 display')
    p.add_argument('command', nargs=argparse.REMAINDER)
    p = sub.add_parser('control', help='Start a local FCI controller (not used with the existing robot PC)')
    p.add_argument('--controllers-yaml', required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == 'gamepads':
            gamepads = discover_gamepads()
            for pad in gamepads:
                label = 'MATCH' if pad['compatible'] else 'SKIP'
                print(f'{label} {pad["device"]}: {pad["name"]} — {pad["detail"]}')
            if not gamepads:
                print('No joystick nodes found. Connect/pair the Xbox controller to the station.')
            return 0
        if args.action == 'build':
            validate_build_inputs(args.services or SERVICES)
        env = make_environment(read_config(args.env_file))
        if args.action == 'setup-cups':
            setup_cups(env)
            return 0
        if args.action == 'cups':
            return run_cups(args, env)
        if args.action == 'calibrate':
            return run_calibrate(args, env)
        if args.action == 'doctor':
            report = doctor(env, args.mode)
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                for c in report['checks']:
                    label = 'PASS' if c['ok'] else ('FAIL' if c['required'] else 'NOTE')
                    print(f'{label} {c["name"]}: {c["detail"]}')
                print('D405:', report['d405'])
            return 0 if report['passed'] else 2
        if args.action == 'run' and (args.devices or args.gui) and args.service != 'runtime':
            raise ValueError('--devices and --gui apply to runtime only')
        if args.action == 'client':
            client_route = robot_pc_route(env)
        if args.action == 'control':
            report = doctor(env, 'control')
            if not report['passed']:
                print(json.dumps(report, indent=2, ensure_ascii=False))
                return 2
            source = (ROOT / args.controllers_yaml).resolve()
            if not source.is_file():
                raise ValueError('The measured session controllers.yaml file does not exist')
            target = container_path(args.controllers_yaml)
            command = ['python3', str(CONTAINER_ROOT / 'docker/control_entry.py'),
                       '--robot-ip', env['ROBOT_IP'], '--controllers-yaml', target]
        prefix = compose_prefix(env, getattr(args, 'devices', False), getattr(args, 'gui', False))
        if args.action in ('build', 'run', 'client', 'control'):
            Path(env['DANIEL_CACHE_DIR']).mkdir(parents=True, exist_ok=True)
        if args.action == 'build':
            command = prefix + ['build', *(args.services or SERVICES)]
        elif args.action == 'config':
            command = prefix + ['config']
        elif args.action == 'control':
            command = prefix + ['run', '--rm', '--no-deps', 'control', *command]
        elif args.action == 'client':
            profile = write_client_profile(env, client_route)
            payload = args.command[1:] if args.command[:1] == ['--'] else args.command
            print(f'[daniel-client] ROS_DOMAIN_ID={env["ROS_DOMAIN_ID"]}; '
                  f'DDS on {client_route["source"]} ({client_route["device"]}); '
                  f'robot PC {client_route["robot_pc"]}', flush=True)
            command = prefix + ['run', '--rm', '--no-deps',
                                '-e', 'FASTRTPS_DEFAULT_PROFILES_FILE=' + profile,
                                '-e', 'FASTDDS_DEFAULT_PROFILES_FILE=' + profile,
                                'runtime', *(payload or ['bash'])]
        else:
            payload = args.command
            if payload[:1] == ['--']:
                payload = payload[1:]
            command = prefix + ['run', '--rm', '--no-deps', args.service, *(payload or ['bash'])]
        return subprocess.call(command, env=env)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f'daniel-station: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
