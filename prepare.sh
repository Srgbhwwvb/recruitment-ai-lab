#!/bin/sh
set -eu
mkdir -p .models
base=https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3
for item in tokenizer.json onnx/model.onnx; do
    file=".models/${item##*/}"
    if [ ! -f "$file" ]; then
        curl --retry 3 --connect-timeout 20 --max-time 600 -fsSL "$base/$item" -o "$file.part"
        mv "$file.part" "$file"
    fi
done
shasum -a 256 -c weights.sha256
