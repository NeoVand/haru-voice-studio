# Shared by the GitHub Pages build and the local snapshot downloader.
haru_model_repo='mohsenvand/Haru-4B-ONNX'
haru_model_revision='bcd91dc1834d42f16ae454723e84baf6004c8deb'
if [[ ! "$haru_model_revision" =~ ^[0-9a-f]{40}$ ]]; then
	echo 'An immutable Haru model revision is required in scripts/model-source.sh.' >&2
	exit 1
fi
