#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/persistent/projects/radeon-sort"
REFERENCE_DIR="/persistent/projects/reference-franka"
VENV_PYTHON="/workspace/rdna/bin/python"

test -x "${VENV_PYTHON}" || {
  echo "Missing ${VENV_PYTHON}; rebuild the ROCm virtual environment first."
  exit 1
}

test -d "${REFERENCE_DIR}/franka_fruit_pick" || {
  echo "Missing reference project at ${REFERENCE_DIR}."
  exit 1
}

REFERENCE_BUILD_SCENE="${REFERENCE_DIR}/franka_fruit_pick/build_scene.py"
COMPAT_PATCH="${PROJECT_DIR}/patches/reference-soft-gripper.patch"

if ! grep -q "robot_mjcf_path" "${REFERENCE_BUILD_SCENE}"; then
  echo "Applying the RadeonSort soft-gripper compatibility patch."
  patch --directory="${REFERENCE_DIR}" --forward --strip=1 < "${COMPAT_PATCH}"
fi

cd "${PROJECT_DIR}"
"${VENV_PYTHON}" -m py_compile radeon_sort.py
"${VENV_PYTHON}" -m py_compile evaluate_reliability.py
echo "RadeonSort is ready."
