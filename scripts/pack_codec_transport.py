"""Pack an experimental groupwise Q4 Haru codec for streaming delivery.

uv run --no-project --with numpy --with onnx python scripts/pack_codec_transport.py MODEL NEW_DIRECTORY
Use --verify-against MODEL to check the output against quantize_codec_q4.py.
Add --include-head to also pack the MeanFlow head. Keep the original ONNX graphs.
"""

import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto

BLOCK_BYTES = 2 * 1024 * 1024
MAGIC = b"HQ41"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def q4_block(raw, stride):
    # A MatMul column groups 32 input channels; convolutions group 32 adjacent values.
    shape = (-1, 32, stride)
    groups = np.frombuffer(raw, "<f2").reshape(shape).transpose(0, 2, 1).reshape(-1, 32)
    values = groups.astype(np.float32)
    low = np.minimum(values.min(axis=1), 0)
    high = np.maximum(values.max(axis=1), 0)
    scales = ((high - low) / 15).astype("<f2")
    scales[scales == 0] = 1
    precise = scales.astype(np.float32)[:, None]
    zero = np.clip(np.rint(-low / precise[:, 0]), 0, 15).astype(np.uint8)
    codes = np.clip(np.rint(values / precise) + zero[:, None], 0, 15).astype(np.uint8)
    restored = ((codes.astype(np.float32) - zero[:, None]) * precise).astype("<f2")
    if not np.isfinite(restored).all():
        raise ValueError("Nonfinite reconstructed codec weight")
    restored = restored.reshape(-1, stride, 32).transpose(0, 2, 1).tobytes()
    # Two groups per record: two little-endian FP16 scales, paired zero points,
    # then sixteen low-nibble-first bytes of codes for each group.
    pairs = np.zeros(((len(scales) + 1) // 2, 37), dtype=np.uint8)
    packed_codes = codes[:, ::2] | (codes[:, 1::2] << 4)
    for i in (0, 1):
        scale = scales[i::2].copy().view(np.uint8).reshape(-1, 2)
        side = pairs[:len(scale)]
        side[:, i * 2:i * 2 + 2] = scale
        side[:, 4] |= zero[i::2] << (4 * i)
        side[:, 5 + 16 * i:21 + 16 * i] = packed_codes[i::2]
    return pairs.tobytes(), restored


def eligible_spans(model, graph_name):
    graph = onnx.load(model / (graph_name + ".onnx"), load_external_data=False).graph
    operators = {n.input[1]: n.op_type for n in graph.node
                 if n.op_type in ("MatMul", "Conv") and len(n.input) >= 2}
    filename = graph_name + ".onnx_data"
    spans = []
    for t in graph.initializer:
        if t.data_location != TensorProto.EXTERNAL:
            continue
        location = {v.key: v.value for v in t.external_data}
        if location["location"] != filename:
            raise ValueError(f"Expected a single external shard for {graph_name}")
        op = operators.get(t.name)
        if not op or t.data_type != TensorProto.FLOAT16:
            continue
        shape = tuple(t.dims)
        if len(shape) < 2 or (op == "MatMul" and len(shape) != 2):
            raise ValueError(f"Unsupported shape for {t.name}")
        width = shape[0] if op == "MatMul" else math.prod(shape[1:])
        if width < 32 or width % 32:
            continue
        offset, length = int(location.get("offset", 0)), int(location["length"])
        if length != 2 * math.prod(shape):
            raise ValueError(f"Invalid byte count for {t.name}")
        spans.append((offset, length, shape[1] if op == "MatMul" else 1))
    if not spans:
        raise ValueError(f"No eligible codec weights in {graph_name}")
    return sorted(spans)


def pack_shard(model, out, name, reference):
    filename = name + ".onnx_data"
    source = model / filename
    target = out / (filename + ".hcq4")
    total = source.stat().st_size
    spans = eligible_spans(model, name)
    decoded_hash = hashlib.sha256()
    header_hash = hashlib.sha256()
    blocks = 0
    with source.open("rb") as inp, target.open("xb") as packed:
        packed.write(MAGIC)

        def write_span(length, stride):
            nonlocal blocks
            unit = 64 * stride if stride else 1
            block = BLOCK_BYTES // unit * unit
            if not block or length % unit:
                raise ValueError(f"Unsupported tile for {filename}")
            while length:
                n = min(length, block)
                raw = inp.read(n)
                if len(raw) != n:
                    raise ValueError(f"Truncated source shard {filename}")
                payload, restored = q4_block(raw, stride) if stride else (raw, raw)
                header = struct.pack("<II", n, stride) + hashlib.sha256(restored).digest()
                packed.write(header)
                header_hash.update(header)
                blocks += 1
                packed.write(payload)
                decoded_hash.update(restored)
                length -= n

        for offset, length, stride in spans:
            if offset < inp.tell() or offset + length > total:
                raise ValueError(f"Invalid or overlapping span in {filename}")
            write_span(offset - inp.tell(), 0)
            write_span(length, stride)
        write_span(total - inp.tell(), 0)
    if reference and decoded_hash.hexdigest() != file_hash(reference / filename):
        raise ValueError(f"Restored {filename} differs from Q4 reference")
    return {
        "path": "onnx/" + filename, "packed": target.name,
        "decodedBytes": total, "wireBytes": target.stat().st_size,
        "sourceSha256": file_hash(source), "decodedSha256": decoded_hash.hexdigest(),
        "graphSha256": file_hash(model / (name + ".onnx")),
        "headerIndex": {"blocks": blocks, "sha256": header_hash.hexdigest()},
        "wireSha256": file_hash(target),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path, help="A new, initially absent directory")
    parser.add_argument("--verify-against", type=Path, help="Existing simulated Q4 model")
    parser.add_argument("--include-head", action="store_true", help="Also compress the MeanFlow speech head")
    args = parser.parse_args()
    source = (args.model / "onnx").resolve(strict=True)
    reference = (args.verify_against / "onnx").resolve(strict=True) if args.verify_against else None
    args.output.mkdir()
    try:
        entries = [pack_shard(source, args.output, name, reference) for name in ("encoder", "decoder")]
        if args.include_head:
            entries.append(pack_shard(source, args.output, "head", None))
        manifest = {"format": "haru-codec-q4-v1", "shards": entries}
        report = json.dumps(manifest, indent=2) + "\n"
        (args.output / "codec-pack.json").write_text(report, encoding="utf-8")
    except BaseException:
        shutil.rmtree(args.output)
        raise
    print(report, end="")


if __name__ == "__main__":
    main()
