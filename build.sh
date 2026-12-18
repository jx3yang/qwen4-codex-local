#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -e llama.cpp/.git ]]; then
    git submodule update --init --recursive -- llama.cpp
fi
expected=$(git rev-parse :llama.cpp)
actual=$(git -C llama.cpp rev-parse HEAD)
if [[ "$actual" != "$expected" ]]; then
    echo "Expected llama.cpp $expected, found $actual. Save any local changes and run git submodule update --init -- llama.cpp." >&2
    exit 1
fi
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120-real}" \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build llama.cpp/build --target llama-server llama-cli llama-bench test-chat -j "${JOBS:-2}"
(cd llama.cpp && build/bin/test-chat)
