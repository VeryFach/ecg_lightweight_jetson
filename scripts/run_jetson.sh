#!/usr/bin/env bash
# Build and run the UI on a physical Jetson with host-owned output artifacts.
set -euo pipefail

: "${ECG_JETSON_BASE:?Set ECG_JETSON_BASE to a JetPack-compatible base image}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${ECG_OUTPUT_DIR:-${repo_root}/device_output}"
mkdir -p "${output_dir}"
output_dir="$(cd "${output_dir}" && pwd)"
if [[ ! -w "${output_dir}" ]]; then
  echo "Output directory is not writable: ${output_dir}" >&2
  exit 1
fi
if [[ ! -d /proc/device-tree ]]; then
  echo "Physical Jetson device tree is unavailable" >&2
  exit 1
fi
docker build --build-arg "JETSON_BASE=${ECG_JETSON_BASE}" -t ecg-orin "${repo_root}"
docker run --rm --runtime nvidia --network host \
  --user "$(id -u):$(id -g)" --group-add video \
  --mount "type=bind,src=${output_dir},dst=/opt/ecg-orin-six/device_output" \
  --mount "type=bind,src=/proc/device-tree,dst=/proc/device-tree,readonly" \
  ecg-orin
