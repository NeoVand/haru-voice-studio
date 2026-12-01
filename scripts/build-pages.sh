#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/model-source.sh

# Build the Pages site without copying multi-gigabyte weights from a prepared checkout.
staging=$(mktemp -d "${TMPDIR:-/tmp}/haru-pages.XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
rsync -a --exclude='/models/' static/ "$staging/"

export HARU_PAGES_ASSETS="$staging"
export VITE_HARU_MODEL_BASE_URL="https://huggingface.co/$haru_model_repo/resolve/$haru_model_revision/"
# configure-pages supplies an empty path for a site served from a custom domain.
export HARU_PAGES_BASE="${HARU_PAGES_BASE-/haru-voice-studio}"
pnpm exec vite build

if [[ $(du -sk build-pages | cut -f1) -ge 976562 ]]; then
	echo 'The Pages artifact exceeds the 1 GB site limit.' >&2
	exit 1
fi
