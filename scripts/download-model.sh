#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/model-source.sh

if command -v hf >/dev/null; then
	hub=(hf)
elif command -v uvx >/dev/null; then
	hub=(uvx --from huggingface-hub hf)
else
	echo 'Install the Hugging Face hf CLI or uv, then rerun pnpm model:download.' >&2
	exit 1
fi

"${hub[@]}" download "$haru_model_repo" --revision "$haru_model_revision" \
	--local-dir static/models/haru-4b --include 'onnx/*' --include 'tokenizer*.json' \
	--include 'config.json' --include 'LICENSE*' --include 'THIRD_PARTY_NOTICES.md'
