#!/usr/bin/env bash
# Build-time helper only; never modify users on the Docker host.
set -euo pipefail
uid=${1:?HOST_UID is required}
gid=${2:?HOST_GID is required}
[[ "$uid" =~ ^[0-9]+$ && "$gid" =~ ^[0-9]+$ && "$uid" -gt 0 && "$gid" -gt 0 ]] || {
  echo 'HOST_UID and HOST_GID must be positive, non-root numeric IDs.' >&2
  exit 2
}
if ! getent group "$gid" >/dev/null; then
  groupadd --gid "$gid" daniel
fi
existing=$(getent passwd "$uid" | cut -d: -f1 || true)
if [[ -n "$existing" && "$existing" != daniel ]]; then
  # Ubuntu/CUDA Noble images can already contain ubuntu at UID 1000.
  [[ "$existing" == ubuntu ]] || {
    echo "HOST_UID conflicts with image account '$existing'; choose a compatible base/user mapping." >&2
    exit 2
  }
  usermod --login daniel --home /home/daniel --move-home "$existing"
elif [[ -z "$existing" ]]; then
  useradd --create-home --uid "$uid" --gid "$gid" --shell /bin/bash daniel
fi
usermod --gid "$gid" --shell /bin/bash daniel
mkdir -p /home/daniel/.cache /workspace/daniel_ws
chown "$uid:$gid" /home/daniel /home/daniel/.cache /workspace/daniel_ws
