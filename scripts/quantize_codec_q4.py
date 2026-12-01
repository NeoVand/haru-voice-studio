"""Simulate groupwise Q4 codec weights in a separate Haru browser export.

Usage: python scripts/quantize_codec_q4.py SOURCE_MODEL NEW_MODEL
Requires numpy and onnx. The resulting graphs still store and execute FP16.
Use this output to evaluate speech quality. Packed Q4 speed requires a different export.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def quantize_rows(rows):
    """Simulate an affine 4-bit weight, FP16 scale and 4-bit zero point per 32 values."""
    for first in range(0, len(rows), 96):
        target = rows[first : first + 96]
        blocks = target.astype(np.float32).reshape(len(target), -1, 32)
        low = np.minimum(blocks.min(axis=-1, keepdims=True), 0)
        high = np.maximum(blocks.max(axis=-1, keepdims=True), 0)
        scale = ((high - low) / 15).astype(np.float16).astype(np.float32)
        scale[scale == 0] = 1
        zero = np.clip(np.rint(-low / scale), 0, 15)
        codes = np.clip(np.rint(blocks / scale) + zero, 0, 15)
        target[:] = ((codes - zero) * scale).reshape(target.shape)


def convert_graph(source, output, name):
    graph_name = name + ".onnx"
    graph = onnx.load(source / graph_name, load_external_data=False).graph
    targets = {
        node.input[1]: node.op_type
        for node in graph.node
        if node.op_type in ("MatMul", "Conv") and len(node.input) >= 2
    }
    files, changed = set(), set()
    parameters = saved_bytes = 0
    for tensor in graph.initializer:
        if tensor.data_location != TensorProto.EXTERNAL:
            continue
        fields = {entry.key: entry.value for entry in tensor.external_data}
        filename = fields["location"]
        if Path(filename).name != filename or not filename.startswith(
            graph_name + "_data"
        ):
            raise ValueError(
                f"Unexpected Haru codec shard {filename!r} in {graph_name}"
            )
        files.add(filename)
        if tensor.name not in targets or tensor.data_type != TensorProto.FLOAT16:
            continue
        shape = tuple(tensor.dims)
        matmul = targets[tensor.name] == "MatMul"
        if (matmul and len(shape) != 2) or len(shape) < 2:
            raise ValueError(f"Unsupported weight shape {shape} for {tensor.name}")
        width = shape[0] if matmul else math.prod(shape[1:])
        if width < 32 or width % 32:
            continue
        count = math.prod(shape)
        offset = int(fields.get("offset", 0))
        if (
            int(fields["length"]) != 2 * count
            or offset < 0
            or offset + 2 * count > (source / filename).stat().st_size
        ):
            raise ValueError(f"Invalid external data span for {tensor.name}")
        if filename not in changed:
            # Only private byte copies are ever mapped writable.
            shutil.copyfile(source / filename, output / filename)
            changed.add(filename)
        weights = np.memmap(output / filename, "<f2", "r+", offset=offset, shape=shape)
        quantize_rows(weights.T if matmul else weights.reshape(-1, width))
        weights.flush()
        del weights
        groups = count // 32
        packed_bytes = count // 2 + 2 * groups + (groups + 1) // 2
        saved_bytes += 2 * count - packed_bytes
        parameters += count

    if not changed:
        raise ValueError(f"No eligible external FP16 weights found in {graph_name}")
    total = sum((source / file).stat().st_size for file in files | {graph_name})
    return {
        "eligible_weights": parameters,
        "fp16_graph_and_shard_bytes": total,
        "estimated_packed_graph_and_shard_bytes": total - saved_bytes,
        "graph_sha256": sha256(source / graph_name),
        "changed_shards": {
            file: {
                "source_sha256": sha256(source / file),
                "output_sha256": sha256(output / file),
            }
            for file in sorted(changed)
        },
    }


def convert(source, output):
    if output.is_symlink():
        raise FileExistsError(output)
    source, output = source.resolve(strict=True), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError(
            "The source and output must be separate, non-nested directories"
        )
    output.mkdir()
    try:
        (output / "onnx").mkdir()
        reports = {
            name: convert_graph(source / "onnx", output / "onnx", name)
            for name in ("encoder", "decoder")
        }
        for file in source.rglob("*"):
            if not file.is_file():
                continue
            dest = output / file.relative_to(source)
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(file.resolve(strict=True), dest)
            except OSError:
                shutil.copy2(file, dest)
        print(
            json.dumps(
                {
                    "mode": "FP16 execution with simulated affine Q4 codec weights",
                    "source_model": str(source),
                    "output_model": str(output),
                    "packing_estimate": "32 four-bit weights, one FP16 scale and one four-bit zero point per group",
                    "codec_estimated_packed_bytes": sum(
                        report["estimated_packed_graph_and_shard_bytes"]
                        for report in reports.values()
                    ),
                    "graphs": reports,
                },
                indent=2,
            )
        )
    except BaseException:
        shutil.rmtree(output)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
