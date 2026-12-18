#!/usr/bin/env bash
# Run from the remote PC (any directory).
#   franka.sh setup    build franka_msgs for this PC (copied from the robot PC), once
#   franka.sh desk     open Franka Desk in a dedicated Chrome through an ssh tunnel; close the window to stop
#   franka.sh deploy   copy franka_stream to the robot PC and build it (robot stack must be off)
#   franka.sh start    start robot + gripper + cartesian_stream_controller on the robot PC; Ctrl+C stops
#   franka.sh stop     stop a franka_stream launch left running on the robot PC (e.g. terminal closed)
# Env: FRANKA_PC (franka@192.168.50.1, ssh target), ROBOT_IP (172.16.0.2),
#      FRANKA_ROS2_WS (franka_ros2_ws, on the robot PC), ROS_DOMAIN_ID (from this shell, default 77)
set -euo pipefail
PC="${FRANKA_PC:-franka@192.168.50.1}"
ROBOT_IP="${ROBOT_IP:-172.16.0.2}"
WS="${FRANKA_ROS2_WS:-franka_ros2_ws}"
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
# One ssh connection, reused by every command below: at most one password prompt.
SSH=(ssh -o ControlMaster=auto -o "ControlPath=$HOME/.ssh/franka-stream-%r@%h:%p" -o ControlPersist=120)
ENV="source /opt/ros/jazzy/setup.bash && source ~/$WS/install/setup.bash"
RUNNING='pgrep -f "[r]os2_control_node" >/dev/null'

case "${1:-}" in
  setup)
    mkdir -p "$HERE/.ws/src"
    rsync -a --delete -e "${SSH[*]}" "$PC:$WS/src/franka_msgs/" "$HERE/.ws/src/franka_msgs/" ||
      { echo "franka_msgs not found in ~/$WS/src on $PC" >&2; exit 1; }
    (set +u; source /opt/ros/jazzy/setup.bash && cd "$HERE/.ws" &&
      colcon build --cmake-args -DBUILD_TESTING=OFF) ;;
  desk)
    PORT="${DESK_PORT:-1080}"
    BROWSER="$(command -v google-chrome || command -v google-chrome-stable || command -v chromium || command -v chromium-browser || true)"
    [ -n "$BROWSER" ] || { echo "No Chrome/Chromium found" >&2; exit 1; }
    if ss -ltn | grep -q ":$PORT "; then echo "Port $PORT busy: another Desk tunnel is open?" >&2; exit 1; fi
    "${SSH[@]}" -N -D "$PORT" -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 "$PC" &
    trap 'kill $! 2>/dev/null || true' EXIT
    for _ in $(seq 60); do ss -ltn | grep -q ":$PORT " && break; sleep 0.5; done
    ss -ltn | grep -q ":$PORT " || { echo "ssh tunnel to $PC failed (cable? password?)" >&2; exit 1; }
    echo "Desk: accept the certificate warning (Advanced -> Proceed). Close the window when done."
    "$BROWSER" --user-data-dir="$HOME/.desk-chrome" --no-first-run --proxy-server="socks5://localhost:$PORT" \
      "https://$ROBOT_IP/desk/" >/dev/null 2>&1 ;;
  deploy)
    "${SSH[@]}" "$PC" "if $RUNNING; then echo 'A robot stack is running: stop it first' >&2; exit 1; fi
      mkdir -p ~/franka_stream_ws/src"
    rsync -a --delete -e "${SSH[*]}" "$HERE/franka_stream/" "$PC:franka_stream_ws/src/franka_stream/"
    "${SSH[@]}" "$PC" "$ENV && cd ~/franka_stream_ws && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release" ;;
  start)
    "${SSH[@]}" -t "$PC" "if $RUNNING; then echo 'A robot stack is already running (yours: franka.sh stop)' >&2; exit 1; fi
      $ENV && source ~/franka_stream_ws/install/setup.bash && export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77} &&
      echo \"ROS_DOMAIN_ID=\$ROS_DOMAIN_ID\" && ros2 launch franka_stream robot.launch.py robot_ip:=$ROBOT_IP" ;;
  stop)
    "${SSH[@]}" "$PC" "pkill -INT -f '[r]os2 launch franka_stream' && sleep 3 && echo stopped || echo 'nothing to stop'" ;;
  *) sed -n 2,9p "$0"; exit 2 ;;
esac
