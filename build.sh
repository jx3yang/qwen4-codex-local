#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=752103e9522e2b61f4b71d76f96d0487a1cadb87
if [[ ! -d llama.cpp ]]; then
    git init llama.cpp
    git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$rev"
    git -C llama.cpp checkout --detach FETCH_HEAD
fi
[[ "$(git -C llama.cpp rev-parse HEAD)" == "$rev" ]] || { echo 'Unexpected llama.cpp revision' >&2; exit 1; }
if ! git -C llama.cpp apply --reverse --check ../allowlist.patch 2>/dev/null; then
    if ! git -C llama.cpp apply --reverse --check ../namespace.patch 2>/dev/null; then
        git -C llama.cpp apply ../namespace.patch
    fi
    git -C llama.cpp apply ../allowlist.patch
fi
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-120-real}" \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build llama.cpp/build --target llama-server llama-cli llama-bench test-chat -j "${JOBS:-2}"
(cd llama.cpp && build/bin/test-chat)
