#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")"
root=$PWD
media="$root/.tools/media"
export PATH="$root/.venv/bin:$media/bin:/usr/local/cuda/bin:/usr/bin:/bin"
export CUDACXX=/usr/local/cuda/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-13 CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13
cmake -S vendor/ninfer -B build-native -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release \
    -DNINFER_BUILD_QWEN3_8_27B=OFF -DBUILD_TESTING=OFF -DCMAKE_CXX_FLAGS="-I$media/include" \
    -DNINFER_FFMPEG_LIBRARIES="$media/lib/libavformat.so;$media/lib/libavcodec.so;$media/lib/libavutil.so;$media/lib/libswscale.so" \
    -DNINFER_CURL_LIBRARY="$media/lib/libcurl.so" -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath-link,$media/lib -L$media/lib"
cmake --build build-native --target ninfer-serve -j "${JOBS:-6}"
