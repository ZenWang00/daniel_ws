#!/usr/bin/env bash
set -e
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  source /opt/ros/jazzy/setup.bash
fi
if [[ -f /opt/daniel/franka_ws/install/setup.bash ]]; then
  source /opt/daniel/franka_ws/install/setup.bash
fi
# Do not source franka_stream/setup.bash: it configures the former remote PC.
export PATH="${DANIEL_VENV}/bin:/opt/daniel/bin:$PATH"
export PYTHONPATH="/workspace/daniel_ws/franka_stream:/workspace/daniel_ws/semantic-shared-control:/workspace/daniel_ws/ReKepLab/ReKep${PYTHONPATH:+:$PYTHONPATH}"
if [[ $# -eq 0 ]]; then set -- bash; fi
exec "$@"
