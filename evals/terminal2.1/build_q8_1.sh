#!/usr/bin/env bash
set -eu
src=${1:?pass the llama.cpp checkout}
out=${2:?pass a destination .so}
"${NVCC:-nvcc}" -std=c++17 -arch="${CUDA_ARCH:-sm_100a}" -O3 -shared -use_fast_math -extended-lambda \
    -Xcompiler=-fvisibility=hidden,-ffunction-sections,-fdata-sections,-fPIC -Xlinker=--gc-sections \
    -I"$src/ggml/include" -I"$src/ggml/src" "$(dirname "$0")/q8_1.cu" -o "$out"
