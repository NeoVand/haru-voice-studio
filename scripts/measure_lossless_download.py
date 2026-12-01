"""Measure and verify two lossless download formats for a Haru browser export.

Requires Python 3.14+ with compression.zstd and the zstd CLI. The report used Zstandard 1.5.7.
Files are opened read-only. Sizes count payloads, excluding transport headers.
"""

import argparse
import hashlib
import json
import subprocess
from compression import zstd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BLOCK = 1 << 20
MANIFEST = Path(__file__).resolve().parents[1] / "src/lib/haru/model-files.json"
SHARED_TABLE = "onnx/backbone.onnx_data_8"
TABLE_ALIAS = "onnx/embed.onnx_data"
SHUFFLED = {f"onnx/{name}.onnx_data" for name in ("encoder", "decoder", "head")}


def plain_roundtrip(path):
    size = 0
    restored = hashlib.sha256()
    decoder = zstd.ZstdDecompressor()
    command = ["zstd", "--single-thread", "-q", "-3", "-c", "--", str(path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        with process.stdout as output:
            while frame_part := output.read(BLOCK):
                size += len(frame_part)
                restored.update(decoder.decompress(frame_part, max_length=BLOCK))
                while not decoder.needs_input and not decoder.eof:
                    restored.update(decoder.decompress(b"", max_length=BLOCK))
        if process.wait() != 0:
            raise RuntimeError(f"Zstandard failed on {path}")
    if not decoder.eof:
        raise ValueError(f"Incomplete compressed frame for {path}")
    return size, restored


def measure_file(path, size, shuffle):
    if path.stat().st_size != size:
        raise ValueError(f"Size differs from the download manifest for {path}")
    plain_bytes, restored = plain_roundtrip(path)
    original = hashlib.sha256()
    shuffle_restored = hashlib.sha256()
    shuffled_bytes = 0
    with path.open("rb") as source:
        while block := source.read(BLOCK):
            original.update(block)
            if shuffle:
                # A separate Zstandard frame for each block permits bounded decoding.
                compressed = zstd.compress(block[::2] + block[1::2], level=3)
                shuffled_bytes += len(compressed)
                planes = zstd.decompress(compressed)
                middle = (len(planes) + 1) // 2
                interleaved = bytearray(len(planes))
                interleaved[::2], interleaved[1::2] = planes[:middle], planes[middle:]
                shuffle_restored.update(interleaved)
    if original.digest() != restored.digest():
        raise ValueError(f"Plain Zstandard round trip failed for {path}")
    if shuffle and original.digest() != shuffle_restored.digest():
        raise ValueError(f"Byte-shuffled round trip failed for {path}")
    return {
        "raw_bytes": size,
        "zstd_bytes": plain_bytes,
        "transfer_bytes_with_audio_shuffle": shuffled_bytes if shuffle else plain_bytes,
        "verified_sha256": original.hexdigest(),
    }


def measure(root, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    for name in (TABLE_ALIAS, SHARED_TABLE, *SHUFFLED):
        if name not in manifest:
            raise ValueError(f"Missing {name} in the Haru download manifest")
    files = [name for name in manifest if name != TABLE_ALIAS]

    def unique_file(name):
        return measure_file(root / name, manifest[name], name in SHUFFLED)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(zip(files, pool.map(unique_file, files), strict=True))
    alias = root / TABLE_ALIAS
    with alias.open("rb") as stream:
        alias_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        alias.stat().st_size != manifest[TABLE_ALIAS]
        or alias_hash != results[SHARED_TABLE]["verified_sha256"]
    ):
        raise ValueError(
            "The vocabulary shards differ; this export cannot use the shared download"
        )
    totals = {
        key: sum(result[key] for result in results.values())
        for key in ("raw_bytes", "zstd_bytes", "transfer_bytes_with_audio_shuffle")
    }
    print(
        json.dumps(
            {
                "zstd_cli": subprocess.check_output(
                    ["zstd", "--version"], text=True
                ).strip(),
                "zstd_library_version": zstd.zstd_version,
                "zstd_level": 3,
                "audio_block_bytes": BLOCK,
                "shared_vocabulary_alias": {TABLE_ALIAS: SHARED_TABLE},
                "raw_bytes_before_deduplication": sum(manifest.values()),
                "unique_download_totals": totals,
                "unique_files": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="browser export containing the onnx directory"
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    measure(args.model, args.manifest)
