"""Create an experimental Haru browser model with ternary backbone MLPs.

Usage: python scripts/quantize_ternary_mlp.py SOURCE_MODEL NEW_MODEL
Requires numpy and onnx. Uses the browser export's Q8 weights as its source.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import onnx
from export_backbone import Shards
from onnx import TensorProto, helper


def read_tensor(tensor, folder):
    fields = {entry.key: entry.value for entry in tensor.external_data}
    dtype = helper.tensor_dtype_to_np_dtype(tensor.data_type).newbyteorder("<")
    shape = tuple(tensor.dims)
    if int(fields["length"]) != np.prod(shape) * dtype.itemsize:
        raise ValueError(f"Unexpected external tensor length for {tensor.name}")
    return np.memmap(
        folder / fields["location"],
        mode="r",
        dtype=dtype,
        offset=int(fields.get("offset", 0)),
        shape=shape,
    )


def ternarize(q8, scales, zeros):
    """Fit {-a, 0, +a} to each block of 32 dequantized weights."""
    rows, blocks, width = q8.shape
    if width != 32 or scales.shape != (rows, blocks) or zeros.shape != scales.shape:
        raise ValueError("Expected one Q8 scale and zero point per 32 weights")
    if q8.dtype != np.uint8 or zeros.dtype != np.uint8 or scales.dtype != np.float32:
        raise ValueError("Expected UINT8 Q8 weights and zero points and FP32 scales")
    packed = np.empty((rows, blocks, 8), dtype=np.uint8)
    result_scales = np.empty_like(scales, subok=False)
    for first in range(0, rows, 256):
        span = slice(first, first + 256)
        # Within each group the positive Q8 scale factors out of the fit.
        centered = np.subtract(q8[span], zeros[span, :, None], dtype=np.int16)
        magnitude = np.abs(centered)
        total = magnitude.sum(axis=-1, dtype=np.int16)
        count = np.full(total.shape, width, dtype=np.int16)
        # A nearest-centroid assignment followed by its least-squares scale
        # update. Max possible sum is 32 * 255, which fits in int16.
        for _ in range(8):
            cutoff = (total + (2 * count - 1)) // (2 * count)
            active = (magnitude >= cutoff[..., None]) & (magnitude != 0)
            new_total = np.einsum("...i,...i->...", magnitude, active, dtype=np.int16)
            new_count = np.maximum(active.sum(axis=-1, dtype=np.int16), 1)
            if np.array_equal(total, new_total) and np.array_equal(count, new_count):
                break
            total, count = new_total, new_count
        scale = np.divide(total, count, dtype=np.float32)
        result_scales[span] = scales[span] * scale
        # ORT defaults to zero point 2 at 2 bits. The fourth code (0) is unused.
        codes = (2 + np.sign(centered) * active).astype(np.uint8)
        packed[span] = (
            codes[..., 0::4]
            | (codes[..., 1::4] << 2)
            | (codes[..., 2::4] << 4)
            | (codes[..., 3::4] << 6)
        )
    return packed, result_scales


def convert_graph(source, output):
    graph = onnx.load(source / "backbone.onnx", load_external_data=False)
    tensors = {t.name: t for t in graph.graph.initializer}
    shards = Shards(output, "backbone")
    replacements, removed = {}, set()
    projections = set()
    try:
        for node in graph.graph.node:
            if node.op_type != "MatMulNBits" or len(node.input) < 2:
                continue
            match = re.fullmatch(
                r"model_layers_(\d+)_mlp_(gate_proj|up_proj|down_proj)_MatMul_weight_quant",
                node.input[1],
            )
            if not match:
                continue
            attrs = {attr.name: attr for attr in node.attribute}
            if (
                len(node.input) != 4
                or attrs["bits"].i != 8
                or attrs["block_size"].i != 32
            ):
                raise ValueError(f"Unsupported Q8 layout at {node.name}")
            q, s, z = node.input[1:]
            key = (int(match[1]), match[2])
            if key in projections or any(
                name in replacements or name in removed for name in (q, s, z)
            ):
                raise ValueError(f"Repeated MLP initializer at {node.name}")
            projections.add(key)
            packed, scales = ternarize(
                *(read_tensor(tensors[name], source) for name in (q, s, z))
            )
            replacements[q] = shards.put(q, packed)
            replacements[s] = shards.put(s, scales)
            removed.add(z)
            attrs["bits"].i = 2
            del node.input[3:]
            if len(projections) % 12 == 0:
                print(f"Converted {len(projections)}/96 projections", flush=True)
        expected = {
            (i, proj)
            for i in range(32)
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
        if projections != expected:
            raise ValueError(
                "Expected exactly the gate, up, and down projections of all 32 layers"
            )
        if any(name in removed for node in graph.graph.node for name in node.input):
            raise ValueError("A retained graph node still uses an MLP zero point")
        retained = []
        for name, tensor in tensors.items():
            if name in removed:
                continue
            if name in replacements:
                tensor = replacements[name]
            elif tensor.data_location == TensorProto.EXTERNAL:
                tensor = shards.put(name, read_tensor(tensor, source))
            retained.append(tensor)
        del graph.graph.initializer[:]
        graph.graph.initializer.extend(retained)
        shards.finish(graph)
    finally:
        if shards.file:
            shards.file.close()
    return shards.count


def link_or_copy(src, dst):
    try:
        os.link(src.resolve(strict=True), dst)
    except OSError:
        shutil.copy2(src, dst)


def convert(source, output):
    if output.is_symlink():
        raise FileExistsError(output)
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and destination must be separate directories")
    metadata = json.loads((source / "onnx" / "backbone.json").read_text())
    output.mkdir()  # An existing destination is never overwritten.
    try:
        (output / "onnx").mkdir()
        for file in source.rglob("*"):
            if not file.is_file():
                continue
            rel = file.relative_to(source)
            if rel.parent == Path("onnx") and re.fullmatch(
                r"backbone\.(?:json|onnx(?:_data(?:_\d+)?)?)", rel.name
            ):
                continue
            (output / rel).parent.mkdir(exist_ok=True, parents=True)
            link_or_copy(file, output / rel)
        metadata["backbone"] = convert_graph(source / "onnx", output / "onnx")
        (output / "onnx" / "backbone.json").write_text(json.dumps(metadata) + "\n")
    except BaseException:
        shutil.rmtree(output)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output)
