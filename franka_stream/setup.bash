# Source in every terminal that talks to the robot:   source <repo>/setup.bash
# - ROS 2 Jazzy + franka_msgs built by ./franka.sh setup
# - ROS_DOMAIN_ID (default 77; franka.sh start passes the same value to the robot PC)
# - Fast DDS restricted to the interface that reaches the robot PC (a VPN otherwise breaks discovery)
# - this folder on PYTHONPATH, so `from franka_client import Franka` works from anywhere
_fs_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
if [ -f "$_fs_dir/.ws/install/setup.bash" ]; then
  source "$_fs_dir/.ws/install/setup.bash"
else
  echo "[franka_stream] franka_msgs missing: run $_fs_dir/franka.sh setup (gripper/recover need it)" >&2
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}"
export PYTHONPATH="$_fs_dir${PYTHONPATH:+:$PYTHONPATH}"

_fs_pc="${FRANKA_PC:-franka@192.168.50.1}"; _fs_pc="${_fs_pc#*@}"
_fs_ip="$(ip route get "$_fs_pc" 2>/dev/null | sed -n 's/.* src \([0-9.]*\).*/\1/p')"
if [ -n "$_fs_ip" ]; then
  mkdir -p "$HOME/.cache/franka_stream"
  export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/.cache/franka_stream/fastdds.xml"
  cat > "$FASTRTPS_DEFAULT_PROFILES_FILE" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor><transport_id>robot_link</transport_id><type>UDPv4</type>
      <interfaceWhiteList><address>$_fs_ip</address></interfaceWhiteList></transport_descriptor>
  </transport_descriptors>
  <participant profile_name="robot_link" is_default_profile="true"><rtps>
    <userTransports><transport_id>robot_link</transport_id></userTransports>
    <useBuiltinTransports>false</useBuiltinTransports></rtps></participant>
</profiles>
EOF
  echo "[franka_stream] ROS_DOMAIN_ID=$ROS_DOMAIN_ID, DDS on $_fs_ip (towards robot PC $_fs_pc)"
else
  echo "[franka_stream] robot PC $_fs_pc not reachable: DDS left on all interfaces (check cable/network)" >&2
fi
unset _fs_dir _fs_pc _fs_ip
