#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models
cd models
url=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06
while read -r digest file; do
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 5 --continue-at - "$url/$file" -o "$file.part"
        echo "$digest  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    else
        echo "$digest  $file" | sha256sum -c -
    fi
done < ../SHA256SUMS
