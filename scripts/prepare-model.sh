#!/usr/bin/env bash
# One-time build step on a developer machine. The running app uses only static files.
set -euo pipefail
project_root=$(cd "$(dirname "$0")/.." && pwd)
cache_dir="${XDG_CACHE_HOME:-$HOME/.cache}/haru-browser"
weights="${HARU_CHECKPOINT_DIR:-$cache_dir/checkpoint}"
source_dir="$cache_dir/source-7fe6b76"
model_root="$project_root/static/models/haru-4b"
checkpoint_rev=8d6e83bcd3701a76fc27a764965665da1df7da78
source_rev=7fe6b7665f8bf035998f401f8cb779fbe53f2751
hub="https://huggingface.co/higurashi-ai/Haru-4B/resolve/$checkpoint_rev"
mkdir -p "$cache_dir" "$weights" "$model_root/onnx"

if [[ ! -f "$source_dir/haru/haru/config.py" ]]; then
    mkdir -p "$source_dir"
    curl -fsSL --retry 3 "https://codeload.github.com/higurashi-ai/Haru/tar.gz/$source_rev" |
        tar -xz --strip-components=1 -C "$source_dir"
fi
if [[ ! -f "$weights/config.json" ]]; then
    curl -fsSL --retry 3 "$hub/config.json" -o "$weights/config.json"
fi
if [[ ! -f "$weights/model.safetensors" ]]; then
    curl -fL --retry 3 -C - "$hub/model.safetensors" -o "$weights/model.safetensors.part"
    mv "$weights/model.safetensors.part" "$weights/model.safetensors"
fi
uv run --no-project --python 3.12 python - "$weights/model.safetensors" <<'PY'
import hashlib, pathlib, sys
with pathlib.Path(sys.argv[1]).open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != 'ad2c3534ef6bd88525e22e5da3ac4fb739368406bf3b1c852cbafbade647c0fa':
        sys.exit('The Haru checkpoint failed its SHA-256 check. Replace the incomplete checkpoint and retry.')
PY

runtime=(uv run --no-project --python 3.12 --with numpy==2.5.5 --with onnx==1.23.2
    --with torch==2.15.0 --with transformers==5.24.1 --with safetensors==0.8.0)
export PYTHONPATH="$source_dir/haru${PYTHONPATH:+:$PYTHONPATH}"
"${runtime[@]}" python "$project_root/scripts/export_backbone.py" "$weights" "$model_root"
"${runtime[@]}" python "$project_root/scripts/export_audio.py" "$weights" "$model_root/onnx"
cp "$source_dir/LICENSE" "$model_root/LICENSE"
cp "$source_dir/THIRD_PARTY_NOTICES.md" "$model_root/THIRD_PARTY_NOTICES.md"
