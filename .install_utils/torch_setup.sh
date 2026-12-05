#!/bin/bash
# CPU PyTorch for the RL controller, the MPC critic and On-Track-SysID. The Dockerfile runs it at `docker compose build`;
# it also works by hand inside a container or on a host.
set -eo pipefail

# On x86 take torch from the CPU index, so pip does not pull the CUDA wheels.
# torch>=2.11 requires a setuptools newer than the 58.2.0 that ROS humble needs.
TORCH_INDEX=()
if [[ "$(uname -m)" == "x86_64" ]]; then TORCH_INDEX=(--index-url https://download.pytorch.org/whl/cpu); fi
pip3 install "torch<2.11" "${TORCH_INDEX[@]}"

# Installing torch can bring in a newer setuptools, which breaks ROS 2 Humble's colcon --symlink-install
# (python_req.txt pins this version for that reason), so pin it again afterwards.
pip3 install "setuptools==58.2.0"
