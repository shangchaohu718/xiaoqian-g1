#!/bin/bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
unset PYTHONPATH
exec "${MOTION_PYTHON:-$here/../.venv/bin/python}" -u "$@"
