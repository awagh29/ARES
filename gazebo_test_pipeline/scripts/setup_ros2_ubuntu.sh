#!/usr/bin/env bash
# Run as root inside the dedicated Ubuntu-24.04 WSL distro. Safe to rerun.
set -euo pipefail
source /etc/os-release
if [[ ${ID} != ubuntu || ${VERSION_ID} != 24.04 ]]; then
  echo 'This installer targets Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic.' >&2
  exit 2
fi
if [[ $(id -u) != 0 ]]; then
  echo 'Run through setup_windows.ps1, or sudo bash scripts/setup_ros2_ubuntu.sh.' >&2
  exit 2
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y locales curl ca-certificates software-properties-common
locale-gen en_US.UTF-8
update-locale LANG=en_US.UTF-8
export LANG=en_US.UTF-8
add-apt-repository -y universe
if ! dpkg-query -W -f='${Status}' ros2-apt-source 2>/dev/null | grep -q 'install ok installed'; then
  release=$(curl --fail --silent --show-error --location https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')
  package=$(mktemp --suffix=.deb)
  trap 'rm -f "$package"' EXIT
  curl --fail --show-error --location --retry 3 \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${release}/ros2-apt-source_${release}.noble_all.deb" -o "$package"
  dpkg -i "$package"
fi
apt-get update
apt-get install -y ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-rmw-cyclonedds-cpp \
  python3-numpy python3-scipy python3-yaml python3-matplotlib python3-pytest python3-venv \
  ffmpeg mesa-utils libgl1-mesa-dri
# An unprivileged runtime account, without a stored password or passwordless sudo.
# Administrative changes remain available explicitly via `wsl -u root`.
if ! id ares >/dev/null 2>&1; then useradd --create-home --shell /bin/bash ares; fi
for group in video render; do
  if getent group "$group" >/dev/null; then usermod -aG "$group" ares; fi
done
python3 - <<'PY'
import configparser
from pathlib import Path
path = Path('/etc/wsl.conf')
if path.exists() and not path.with_suffix('.conf.before-ares').exists():
    path.with_suffix('.conf.before-ares').write_bytes(path.read_bytes())
config = configparser.ConfigParser()
config.read(path)
if not config.has_section('user'):
    config.add_section('user')
config['user']['default'] = 'ares'
with path.open('w') as stream:
    config.write(stream)
PY
echo 'Installed Ubuntu 24.04 runtime: ROS 2 Jazzy, Gazebo Harmonic, Python test dependencies and ffmpeg.'
