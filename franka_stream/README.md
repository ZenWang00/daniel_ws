# franka_stream: Cartesian control of the Franka FR3 from a remote PC

From your PC you send **Cartesian poses** (position + orientation) over ROS 2. The robot PC
executes them in **position control**. A 1 kHz controller smooths them with velocity,
acceleration and jerk limits (Ruckig) and passes them to the Franka Cartesian pose interface.
The robot does the tracking and the inverse kinematics. It is meant mainly for **streaming**
(teleoperation, policies), but it also has point-to-point motion and the gripper.

```
Remote PC (yours)                              Robot PC (franka@192.168.50.1)         Robot
franka_client.py ── /cartesian_stream_controller/target ──▶ cartesian_stream_controller ──▶ FCI
                 ◀── /franka_robot_state_broadcaster/current_pose ── broadcaster       172.16.0.2
                 ◀─▶ /franka_gripper/* (gripper actions)
franka.sh ──ssh──▶ start / build / Desk tunnel
```

| File | Runs on | What it does |
|---|---|---|
| `franka.sh` | remote PC | `setup`, `desk`, `deploy`, `start`, `stop` (see below) |
| `franka_client.py` | remote PC | Python library + command line |
| `stream_demo.py` | remote PC | streaming example: a circle from the current pose |
| `xbox_teleop.py` | remote PC | USB Xbox stick preview and three-axis FR3 translation |
| `setup.bash` | remote PC | source it in every terminal: ROS, franka_msgs, ROS domain, DDS network settings |
| `franka_stream/` | robot PC | the C++ controller, its configuration and the launch file |

The thesis workspace also contains the [held-pencil / two-mug workflow](Pencil-Mugs-README.md):
real RGB-D capture, SAM2/DINOv2 keypoints, VLM roles and an adapter for the original
Two-Vase-Tulip controller. That experiment reads the local Xbox directly without LB.
It reuses the shared-control logic, with the initial stem-axis restriction relaxed to accept
any finite, nonzero axis. Physical trials have produced motion, but insertion has not been
completed: joint-limit and joint-velocity/continuity faults remain unresolved. Its setup,
visual-cache behavior and offline tests are documented separately. The thesis workflow
also requires the sibling `ReKepLab/`, `camera_calibration/` and `semantic-shared-control/`
directories; cloning this repository alone supplies the general Cartesian client, not those dependencies.

---

## 1. Setup (one time per PC)

**Network.** Connect your PC to the robot PC (direct cable or the lab switch).

| Machine | Address |
|---|---|
| your PC | e.g. `192.168.50.2/24`, any free address in `192.168.50.0/24` |
| robot PC | `192.168.50.1`, ssh user `franka` |
| robot (Control, reachable only from the robot PC) | `172.16.0.2` |

On Ubuntu, create a NetworkManager profile (`<interface>` from `ip -br link`):
```bash
sudo nmcli con add type ethernet ifname "" con-name franka-direct ipv4.method manual \
  ipv4.addresses 192.168.50.2/24 ipv4.never-default yes ipv6.method disabled connection.autoconnect no
sudo nmcli con up franka-direct ifname <interface>
ping -c 3 192.168.50.1
```

**Software.** Ubuntu 24.04 with ROS 2 Jazzy, plus:
```bash
sudo apt install ros-jazzy-control-msgs ros-jazzy-controller-manager-msgs python3-numpy rsync
```
Install Google Chrome or Chromium too, for Desk.

**SSH key (recommended).** Without a key every `franka.sh` command asks for the `franka`
password, once per command. With a key it doesn't ask:
```bash
ssh-keygen -t ed25519            # only if you have no key yet
ssh-copy-id franka@192.168.50.1
```

**Clone and set up the client.**
```bash
git clone https://github.com/paolofrance/franka_stream.git ~/franka_stream
cd ~/franka_stream
./franka.sh setup                # copies franka_msgs from the robot PC and builds it in .ws/
```
`setup` uses exactly the `franka_msgs` version of the robot PC: it is not available from apt.

**Build the controller on the robot PC.** Needed once, and again after every change in
`franka_stream/`. The robot stack must be stopped:
```bash
./franka.sh deploy
```
It copies `franka_stream/` to `~/franka_stream_ws` of user `franka` on the robot PC and builds it
there, against the existing `~/franka_ros2_ws` (franka_ros2 v3.5.3). Nothing else on the robot PC
is touched. The robot PC already has the RT kernel, the `realtime` group and `ros-jazzy-ruckig`.

**Configuration.** Everything has a default. Override it with environment variables, for
example in your `~/.bashrc`:

| Variable | Default | Meaning |
|---|---|---|
| `FRANKA_PC` | `franka@192.168.50.1` | ssh target of the robot PC (`user@host` or an alias from `~/.ssh/config`) |
| `ROBOT_IP` | `172.16.0.2` | robot (Control) address, as seen from the robot PC |
| `FRANKA_ROS2_WS` | `franka_ros2_ws` | franka_ros2 workspace in the home of the robot PC user |
| `ROS_DOMAIN_ID` | `77` | ROS domain; `franka.sh start` passes yours to the robot PC, so both sides always match |

---

## 2. Every session

Run all commands **from your PC**, in the repository folder:
```bash
cd ~/franka_stream
```
(`./franka.sh` only works from here. From any other folder use the full path, e.g. `~/franka_stream/franka.sh`.)

### 2.1 Desk: unlock the robot and activate FCI

```bash
./franka.sh desk
```
It opens an ssh tunnel and a dedicated Chrome window (profile `~/.desk-chrome`) on
`https://172.16.0.2/desk/`. The first time, accept the certificate warning (*Advanced → Proceed*).

In Desk:
1. Release the physical stop button by hand, if it is pressed.
2. **Unlock joints** (padlock icon).
3. **Execution** mode.
4. Top-right menu → **Activate FCI**.

Keep the Desk window open while you work. Closing it also closes the tunnel, but FCI stays active.

### 2.2 Terminal 1: start the robot

```bash
./franka.sh start
```
This starts the FR3 driver, the gripper, the state broadcaster and `cartesian_stream_controller`
on the robot PC. Wait for the line:
```
[cartesian_stream_controller]: Active: holding [x y z]
```
From then on the robot **holds its current pose**, in position control and therefore stiff,
until it receives a target. Keep this terminal open: **Ctrl+C stops everything**.

### 2.3 Terminal 2: command the robot

```bash
cd ~/franka_stream
source setup.bash                              # ROS, franka_msgs, ROS domain, DDS settings

./franka_client.py pose                        # current pose and gripper opening
./franka_client.py move 0.45 0.0 0.35          # go to x y z [m], same orientation
./franka_client.py move 0.45 0.0 0.35 1 0 0 0  # ... with quaternion qx qy qz qw (gripper pointing down)
./franka_client.py open                        # open the gripper (8 cm)
./franka_client.py close                       # close at 20 N, whatever the object width
./franka_client.py recover                     # after a reflex (see 5.)
```
For the first test: read the pose with `pose`, then `move` to 2 cm above it.

**Streaming demo**: a horizontal circle that starts and ends at the current pose, with fixed
orientation. Ctrl+C stops sending targets and the robot brakes:
```bash
./stream_demo.py                    # r=5 cm, 6 s per lap, 2 laps, 50 Hz
./stream_demo.py 0.03 4 1 100       # radius [m], period [s], laps, rate [Hz]
```
It is also the shortest example of how to use the library: see [`stream_demo.py`](stream_demo.py).

**Standalone Xbox translation (USB, Linux; LB required).** This is `xbox_teleop.py`;
the two-mug shared-control entry `two_vase_franka.py` does not require LB.
Plug the controller into your PC. From the repository
directory, run the preview and try each stick. It reads the USB device locally and prints
the requested stick velocity in cm/s. You can do this with the robot switched off.

```bash
python3 xbox_teleop.py
```

| Input | End-effector translation in the FR3 base frame |
|---|---|
| Left stick up / down | +X / −X |
| Left stick left / right | +Y / −Y |
| Right stick up / down | +Z / −Z |
| Hold LB (left bumper) | Enable translation while held |

For physical motion, clear the travel area and keep the physical stop within reach.
Activate FCI in Desk and wait for `Active: holding` in terminal 1 (section 2.2).
Use a single source of motion commands. Exit the preview with Ctrl+C, then run in terminal 2:

```bash
source setup.bash
python3 xbox_teleop.py --live
```

Release LB and center both sticks. Hold LB, wait for `Enabled`, then move a stick
slightly. Speed is proportional to stick deflection, up to 3 cm/s in any direction.
The program holds the orientation measured at enable and reads the workspace bounds
from the running controller. Release LB to stop sending targets. With the default
controller settings braking begins after 0.2 s without a target. Stale pose feedback
disarms the input. After unplugging, reconnect the pad and restart the command.
Use `--device /dev/input/js1` if Linux assigned a different joystick number.

### 2.4 End of session

1. Ctrl+C in terminal 1. If that terminal was closed, use `./franka.sh stop` (it stops only a franka_stream launch).
2. In Desk: **Deactivate FCI** and **Lock joints**.
3. Close the Desk window: this also closes the tunnel.

---

## 3. Python usage

```python
from franka_client import Franka      # works from anywhere after `source setup.bash`
import time
import numpy as np

r = Franka()                          # connects and waits for the robot pose (max 10 s)
xyz, quat = r.pose()                  # measured pose
```

| Method | What it does |
|---|---|
| `r.pose()` | `(xyz, quat)`: measured flange/TCP pose (`O_T_EE`) in the base frame `fr3_link0`. `xyz` in m, `quat = [x, y, z, w]` |
| `r.stream(xyz, quat=None)` | **non-blocking**: sends one absolute target. Call it in a loop (10–200 Hz). Without `quat` it keeps the last commanded orientation |
| `r.move_to(xyz, quat=None, speed=0.1, angular_speed=0.5, tol=0.002, timeout=5.0)` | **blocking**: straight line + slerp from the current pose, then waits until it arrives. Returns `True`/`False` |
| `r.open(wait=True)` | opens the gripper (8 cm) |
| `r.close(force=20.0, wait=True)` | closes and squeezes with `force` N, whatever the object width |
| `r.move_gripper(width, speed=0.1, wait=True)` | moves the fingers to `width` m, without force |
| `r.grasp(width=0.0, force=20.0, speed=0.1, wait=True)` | grasp with force |
| `r.width()` | current gripper opening [m] |
| `r.recover()` | recovery after a reflex: clears the error and restarts from the measured pose |
| `r.shutdown()` | closes the ROS node |

With `wait=False` the gripper commands return at once: use this inside a streaming loop.

**Streaming example** (5 cm circle in the xy plane, at 50 Hz):
```python
for k in range(500):
    a = 2 * np.pi * k / 500
    r.stream(xyz + 0.05 * np.array([np.cos(a) - 1, np.sin(a), 0]), quat)
    time.sleep(0.02)
r.move_to(xyz, quat)                  # back to the start point
r.shutdown()
```

**Example from a policy or a joystick** (relative actions → absolute target):
```python
target, q = r.pose()
while running:
    dxyz, grip = policy(...)          # displacement for this step
    target = target + dxyz
    r.stream(target, q)
    if grip_changed:
        r.close(wait=False) if grip else r.open(wait=False)
    time.sleep(1 / 30)
```
Integrate the target, not the measured pose: that way the robot's lag does not accumulate error.

---

## 4. How the controller behaves

- **At start** the reference is the measured pose: the robot does not move until a target arrives.
- **Absolute targets**: each message is a full pose, so a lost message does not make anything drift.
- **Watchdog**: if no target arrives for **0.2 s**, the robot brakes smoothly to a stop and holds
  that pose. The next `stream()` starts again from there. Stopping your program is enough to stop the robot.
- **Workspace**: targets are clamped into a box in the base frame (x 0.00–0.85, y ±0.70,
  z 0.02–0.90 m). If the robot is outside the box at start, terminal 1 prints a warning: the
  first target would pull it inside.
- **Targets too far away**: a target more than **15 cm or 0.8 rad** from the current reference
  is **rejected**, with a warning in terminal 1, and the robot stays where it is. For large moves
  use `move_to()`, which interpolates, or stream in small steps.
- **Reference limits** (per axis): 0.3 m/s, 2 m/s², 30 m/s³; 1 rad/s, 5 rad/s², 50 rad/s³.
  These constrain the Cartesian reference, not individual joint motion. The two-mug
  preparation script writes lower session-specific values; neither setting guarantees
  compliance with position-dependent joint-velocity limits after inverse kinematics.
- **Collision thresholds**: those of the official Franka examples (30–40 N force), set at every start.

All parameters are in [`franka_stream/config/controllers.yaml`](franka_stream/config/controllers.yaml).
After a change: Ctrl+C in terminal 1, then `./franka.sh deploy` and `./franka.sh start`.

---

## 5. Limits and safety

- **No compliance**: the robot is stiff. A contact or a collision triggers the collision reflex
  and the robot stops. This controller has no joint-margin or singularity avoidance;
  Cartesian targets can cause joint-limit or joint-velocity faults after inverse kinematics.
- **After a reflex**: `./franka_client.py recover`, or `r.recover()`. If that is not enough:
  Ctrl+C in terminal 1, check Desk (physical stop, FCI) and run `./franka.sh start` again.
- The workspace box does not know about the table or obstacles: set `workspace_min`/`max` for
  your cell.
- These software protections **do not replace the physical stop**: keep it in your hand.

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `./franka.sh: No such file or directory` | You are not in the repository folder: `cd ~/franka_stream`, or use the full path |
| `ssh: connect ... No route to host` | Cable or network profile: `nmcli con up franka-direct`, then `ping 192.168.50.1` |
| `franka.sh` asks for a password every time | No SSH key: `ssh-copy-id franka@192.168.50.1` |
| `franka.sh desk`: `Port 1080 busy` | A Desk tunnel is already open: use that window, or `pkill -f 'ssh -N -D 1080'` |
| Desk does not open | It needs the tunnel: open Desk with `./franka.sh desk`, not with a normal browser |
| `start`: `A robot stack is already running` | Someone else's stack (e.g. another user's controller) is using the robot: only one can run. If it is a leftover `start` of yours: `./franka.sh stop` |
| `start`: `Connection timeout` / `could not connect to robot` | FCI not active or joints locked in Desk. From the robot PC: `ping 172.16.0.2` |
| `start` ends right after `Active` | Robot in error or stop pressed: Desk, release the stop, activate FCI again |
| Client: `No robot pose` | Terminal 1 not running, `setup.bash` not sourced, or a different `ROS_DOMAIN_ID` (`echo $ROS_DOMAIN_ID` in both terminals) |
| Client: `No module named franka_msgs` | Run `./franka.sh setup` once, then `source setup.bash` |
| The robot does not follow and terminal 1 says `targets rejected` | Target more than 15 cm or 0.8 rad from the robot: use `move_to` or smaller steps |
| `Overrun detected` warning at start, or rarely during use | Normal: one 1 ms cycle missed during activation. Only check it if it is continuous and the robot stops with `communication_constraints_violation` |
| `Unable to lock the memory` warning | Harmless |
| The robot stops by itself while streaming | Normal if you send no target for 0.2 s (watchdog). Otherwise it is a reflex: `recover` |
| ROS does not communicate but ping works | VPN or firewall. `source setup.bash` again with the cable connected: it must print `DDS on <your IP>`. It restricts DDS to the interface that reaches the robot PC |
| You also need other ROS robots on other networks in the same terminal | `setup.bash` restricts DDS to the robot PC network: use another terminal without it for them |

**Debugging with `ros2`** (terminal 2, after `source setup.bash`):
```bash
ros2 topic echo /franka_robot_state_broadcaster/current_pose --qos-reliability best_effort
ros2 control list_controllers        # cartesian_stream_controller must be "active"
```

---

## 7. Quick reference

```bash
cd ~/franka_stream
./franka.sh setup         # once per PC: franka_msgs
./franka.sh desk          # Desk: unlock + Execution + Activate FCI
./franka.sh start         # T1: robot active, holds its pose (Ctrl+C = stop)
source setup.bash         # T2 (and any terminal using the robot)
./franka_client.py pose | move X Y Z [QX QY QZ QW] | open | close | recover
./stream_demo.py [R PERIOD LAPS HZ]   # streaming circle
./franka.sh stop          # if T1 was closed
./franka.sh deploy        # after changes to franka_stream/ (stack stopped)
```
