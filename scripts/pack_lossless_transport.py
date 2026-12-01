#!/usr/bin/env python3
"""Build reproducible browser gzip payloads for the pinned Haru ONNX snapshot."""
import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import shutil

BLOCK = 4 * 1024 * 1024
ALIAS = "onnx/embed.onnx_data"
PLANES = {f"onnx/{name}.onnx_data" for name in ("head", "encoder", "decoder")}
MANIFEST = Path(__file__).resolve().parents[1] / "src/lib/haru/model-files.json"


def pack(source, output, path, size):
    relative = "transport/lossless-v1/" + path + ".hgz"
    target = output / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    raw = hashlib.sha256()
    length = 0
    with (source / path).open("rb") as reader, target.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=3, fileobj=stream, mtime=0) as zipped:
            while block := reader.read(BLOCK):
                chunks.append(b64encode(hashlib.sha256(block).digest()).decode("ascii"))
                raw.update(block)
                length += len(block)
                if path in PLANES:
                    zipped.write(block[::2])
                    zipped.write(block[1::2])
                else:
                    zipped.write(block)
    if length != size:
        raise ValueError(f"{path}: expected {size} bytes, read {length}")
    with target.open("rb") as stream:
        packed_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    result = dict(file=relative, bytes=target.stat().st_size, decodedBytes=length,
                  layout="planes" if path in PLANES else "plain",
                  sha256=raw.hexdigest(), packedSha256=packed_hash, chunks=chunks)
    print(f"{path}: {size:,} -> {result['bytes']:,}", flush=True)
    return path, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    sizes = json.loads(MANIFEST.read_text())
    inputs = [(p, n) for p, n in sizes.items() if n >= 200_000 and p != ALIAS]
    target = args.output / "transport/lossless-v1"
    target.mkdir(parents=True, exist_ok=False)
    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            entries = dict(pool.map(lambda item: pack(args.source, args.output, *item), inputs))
        transfer = sum(entries[p]["bytes"] if p in entries else n for p, n in sizes.items() if p != ALIAS)
        manifest = dict(blockBytes=BLOCK, downloadBytes=transfer, files=entries)
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        shutil.rmtree(target)
        raise
    print(f"Total model download: {transfer:,} bytes", flush=True)


if __name__ == "__main__":
    main()
