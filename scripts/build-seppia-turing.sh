#!/usr/bin/env bash
# Build the Turing (sm_75) binary. Works on Linux; on Windows use scripts\build-seppia-turing.cmd.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${CUDA_PATH:=/usr/local/cuda}"
export PATH="$CUDA_PATH/bin:$PATH"

cmake -S . -B build/sm75 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSEPPIA_ENABLE_CUDA=ON \
  -DSEPPIA_BUILD_TESTS=OFF \
  -DSEPPIA_BUILD_CLI=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCUDAToolkit_ROOT="$CUDA_PATH"

cmake --build build/sm75 -j "$(nproc 2>/dev/null || echo 4)"

echo
echo "Built build/sm75/seppia"
