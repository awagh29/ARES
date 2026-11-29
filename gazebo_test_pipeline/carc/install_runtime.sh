#!/usr/bin/env bash
# Used by BOTH container recipes; never run this on a CARC host.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
  ros-jazzy-ros-gz ros-jazzy-rmw-cyclonedds-cpp \
  python3-numpy python3-scipy python3-yaml python3-matplotlib python3-pytest \
  ffmpeg python3-pil fonts-dejavu-core libgl1-mesa-dri libegl1 libegl-mesa0 libglx-mesa0 mesa-utils xvfb xauth
rm -rf /var/lib/apt/lists/*
