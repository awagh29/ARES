#!/usr/bin/env bash
set -euo pipefail
_ares_repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
exec "${ARES_CARC_PYTHON:-python3}" "$_ares_repo/gazebo_test_pipeline/carc/campaign.py" single "$@"
