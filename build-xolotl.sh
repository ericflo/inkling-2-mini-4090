#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")"
export PATH="$PWD/.venv/bin:/usr/local/cuda/bin:/usr/bin:/bin"
cmake -S xbuild -B build-xolotl -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF
cmake --build build-xolotl --target xolotl-inkling -j "${JOBS:-5}"
