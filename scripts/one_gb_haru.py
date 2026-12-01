"""Pack Haru's five browser graphs into a lossy, experimental binary/2-bit transport.

Requires numpy and onnx for packing, numpy only for serving or restoring a package.
The HTTP adapter reconstructs the original tensor *types and layouts* so the normal
WebGPU inference path can measure the low-bit checkpoint without storing a second copy.
"""

import argparse
import collections
import json
import math
import re
import shutil
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np


GROUP = 256
CHUNK_GROUPS = 4096
INNER = 39 / 127
MODEL_PREFIX = "/models/haru-4b/"


def external_tensor(tensor):
    from onnx import helper

    ext = {field.key: field.value for field in tensor.external_data}
    dtype = np.dtype(helper.tensor_dtype_to_np_dtype(tensor.data_type)).newbyteorder("<")
    count = math.prod(tensor.dims)
    length = int(ext["length"])
    if count * dtype.itemsize != length:
        raise ValueError(f"Invalid external tensor size for {tensor.name}")
    return dict(file="onnx/" + ext["location"], start=int(ext["offset"]),
                size=length, dtype=dtype.str, count=count)


def read_tensor(root, spec):
    return np.memmap(root / spec["file"], mode="r", dtype=spec["dtype"],
                     offset=spec["start"], shape=(spec["count"],))


def collect(root):
    import onnx

    units = []
    shards = collections.defaultdict(list)
    vocab_sources = None
    for graph_name in ("backbone", "embed", "head", "encoder", "decoder"):
        model = onnx.load(root / f"onnx/{graph_name}.onnx", load_external_data=False)
        tensors = {t.name: t for t in model.graph.initializer if t.external_data}
        used = set()
        for node in model.graph.node:
            if node.op_type not in ("MatMulNBits", "GatherBlockQuantized"):
                continue
            attr = {a.name: a.i for a in node.attribute}
            if attr["bits"] != 8 or attr["block_size"] != 32:
                raise ValueError(f"Expected the block-32 Q8 export at {node.name}")
            gather = node.op_type == "GatherBlockQuantized"
            names = [node.input[0 if gather else 1], node.input[2], node.input[3]]
            sources = [external_tensor(tensors[name]) for name in names]
            count = sources[0]["count"]
            if (sources[1]["count"], sources[2]["count"]) != (count // 32, count // 32):
                raise ValueError(f"Unsupported Q8 layout at {node.name}")
            used.update(names)
            if gather:
                if not vocab_sources:
                    raise ValueError("Missing tied output vocabulary")
                index, originals = vocab_sources
                for orig, tied in zip(originals, sources):
                    a, b = read_tensor(root, orig), read_tensor(root, tied)
                    if len(a) != len(b) or any(not np.array_equal(a[k:k + 2**20], b[k:k + 2**20])
                                                for k in range(0, len(a), 2**20)):
                        raise ValueError("Output vocabulary is not tied to the input table")
            else:
                index = len(units)
                vocab = "/lm_head/" in node.name
                units.append(dict(name=node.name, graph=graph_name, count=count,
                                  sources=sources, bits=2 if vocab else 1))
                if vocab:
                    vocab_sources = (index, sources)
            for source, role in zip(sources, ("q", "scale", "zp")):
                shards[source["file"]].append([source["start"], source["size"], index, role, source["dtype"]])
        for name, tensor in tensors.items():
            if name in used:
                continue
            source = external_tensor(tensor)
            bits = 2 if graph_name != "backbone" and len(tensor.dims) >= 2 and source["count"] >= 8192 else 0
            index = len(units)
            units.append(dict(name=name, graph=graph_name, count=source["count"], sources=[source], bits=bits))
            shards[source["file"]].append([source["start"], source["size"], index,
                                           "float" if bits else "raw", source["dtype"]])
    for records in shards.values():
        records.sort()
        if any(a[0] + a[1] > b[0] for a, b in zip(records, records[1:])):
            raise ValueError("Overlapping external tensors")
    return units, shards


def data_bytes(unit):
    if not unit["bits"]:
        return unit["sources"][0]["size"]
    return math.ceil(unit["count"] / GROUP) * (2 + GROUP * unit["bits"] // 8)


def encode(values, bits):
    magnitude = np.abs(values)
    scale = np.mean(magnitude, axis=1, keepdims=True)
    positive = values >= 0
    if bits == 1:
        levels = np.where(positive, np.float32(1), np.float32(-1))
        codes = np.packbits(positive, axis=1, bitorder="little")
    else:
        scale *= 1.9
        for _ in range(2):
            outer = magnitude > scale * ((1 + INNER) / 2)
            outer_count = np.count_nonzero(outer, axis=1, keepdims=True)
            outer_sum = np.sum(magnitude, where=outer, axis=1, keepdims=True)
            total = np.sum(magnitude, axis=1, keepdims=True)
            scale = ((outer_sum * (1 - INNER) + INNER * total) /
                     (outer_count + INNER**2 * (GROUP - outer_count))).astype(np.float32)
        outer = magnitude > scale * ((1 + INNER) / 2)
        levels = np.where(outer, np.float32(1), np.float32(INNER))
        levels = np.where(positive, levels, -levels)
        unsigned = positive.astype(np.uint8) | (outer.astype(np.uint8) << 1)
        codes = unsigned[:, 0::4] | unsigned[:, 1::4] << 2 | unsigned[:, 2::4] << 4 | unsigned[:, 3::4] << 6
    scales = scale.astype("<f2")
    return codes, scales, levels * scales.astype(np.float32)


def pack(source, dest):
    if dest.exists():
        raise FileExistsError(f"Choose a new package directory: {dest}")
    units, shards = collect(source)
    assets = [p for p in sorted(source.rglob("*")) if p.is_file() and p.relative_to(source).as_posix() not in shards]
    asset_bytes = sum(p.stat().st_size for p in assets)
    estimate = asset_bytes + sum(data_bytes(u) for u in units)
    # Spend the remaining bytes on attention and recurrent projections. Protect smaller
    # matrices first so the extra precision reaches more of the 32 decoder layers.
    priority = sorted((u for u in units if u["bits"] == 1 and "/mlp/" not in u["name"]),
                      key=lambda u: u["count"])
    for unit in priority:
        extra = math.ceil(unit["count"] / GROUP) * GROUP // 8
        if estimate + extra <= 998_500_000:
            unit["bits"] = 2
            estimate += extra
    print(f"Payload and assets: {estimate:,} bytes before index", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        for p in assets:
            target = stage / p.relative_to(source)
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, target)
        public_units = []
        errors = collections.defaultdict(lambda: [0., 0.])
        with (stage / "weights.bin").open("wb") as out:
            for i, unit in enumerate(units):
                bits, count = unit["bits"], unit["count"]
                arrays = [read_tensor(source, s) for s in unit["sources"]]
                public_units.append([out.tell(), count, bits])
                if not bits:
                    arrays[0].tofile(out)
                    continue
                groups = math.ceil(count / GROUP)
                for g in range(0, groups, CHUNK_GROUPS):
                    start, end = g * GROUP, min((g + CHUNK_GROUPS) * GROUP, count)
                    x = arrays[0][start:end].astype(np.float32)
                    if len(arrays) == 3:
                        x = x.reshape(-1, 32)
                        x -= arrays[2][start // 32:end // 32, None]
                        x *= arrays[1][start // 32:end // 32, None]
                    x = x.reshape(-1)
                    if len(x) % GROUP:
                        x = np.pad(x, (0, GROUP - len(x) % GROUP))
                    x = x.reshape(-1, GROUP)
                    codes, scales, restored = encode(x, bits)
                    records = np.concatenate([scales.view(np.uint8), codes], axis=1)
                    out.write(records.tobytes())
                    error = errors[(unit["graph"], bits)]
                    error[0] += np.sum((x - restored)**2, dtype=np.float64)
                    error[1] += np.sum(x**2, dtype=np.float64)
                if i % 20 == 0:
                    print(f'{unit["graph"]} {i + 1}/{len(units)}: {out.tell():,} bytes', flush=True)
        index = dict(version=1, group=GROUP, units=public_units, shards={
            name: dict(size=(source / name).stat().st_size, records=records) for name, records in shards.items()
        })
        (stage / "index.json").write_text(json.dumps(index, separators=(",", ":")) + "\n")
        size = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
        if size > 1_000_000_000:
            raise ValueError(f"Package exceeds 1 GB: {size}")
        stage.rename(dest)
    print(json.dumps(dict(packageBytes=size, relativeWeightRMSE={
        f"{name}-{bits}bit": math.sqrt(err / total) for (name, bits), (err, total) in errors.items()
    }), indent=2), flush=True)


class Package:
    def __init__(self, root):
        self.root = root
        self.index = json.loads((root / "index.json").read_text())
        if self.index["version"] != 1 or self.index["group"] != GROUP:
            raise ValueError("Unsupported packed format")
        if any(not re.fullmatch(r"onnx/(backbone|embed|encoder|decoder|head)\.onnx_data(?:_[0-9]+)?", name)
               for name in self.index["shards"]):
            raise ValueError("Invalid external weights filename")
        self.data = np.memmap(root / "weights.bin", mode="r", dtype=np.uint8)

    def contents(self, shard):
        cursor = 0
        for start, size, unit_id, role, dtype in shard["records"]:
            if start != cursor:
                yield bytes(start - cursor)
            offset, count, bits = self.index["units"][unit_id]
            if role == "raw":
                for k in range(0, size, 2**20):
                    yield self.data[offset + k:offset + min(k + 2**20, size)].tobytes()
            elif role == "zp":
                for k in range(0, size, 2**20):
                    yield bytes([128]) * min(2**20, size - k)
            else:
                stride = 2 + GROUP * bits // 8
                for g in range(0, math.ceil(count / GROUP), CHUNK_GROUPS):
                    groups = min(CHUNK_GROUPS, math.ceil(count / GROUP) - g)
                    rows = self.data[offset + g * stride:offset + (g + groups) * stride].reshape(groups, stride)
                    scales = rows[:, :2].copy().view("<f2").astype(np.float32)
                    n = min(count - g * GROUP, groups * GROUP)
                    if role == "scale":
                        yield np.repeat(scales / 127, GROUP // 32).astype(dtype)[:n // 32].tobytes()
                        continue
                    codes = rows[:, 2:]
                    if bits == 1:
                        values = np.unpackbits(codes, bitorder="little", axis=1) * 254 + 1
                    else:
                        idx = np.empty((groups, GROUP), dtype=np.uint8)
                        for k in range(4):
                            idx[:, k::4] = (codes >> (2 * k)) & 3
                        values = np.array([89, 167, 1, 255], dtype=np.uint8)[idx]
                    if role == "float":
                        values = ((values.astype(np.float32) - 128) * (scales / 127)).astype(dtype)
                    yield values.reshape(-1)[:n].tobytes()
            cursor = start + size
        if cursor != shard["size"]:
            yield bytes(shard["size"] - cursor)


def serve(package, port):
    class Handler(BaseHTTPRequestHandler):
        def serve_file(self, head):
            path = unquote(urlsplit(self.path).path)
            if not path.startswith(MODEL_PREFIX):
                return self.send_error(404)
            name = path[len(MODEL_PREFIX):]
            if not name or any(s in (".", "..", "") for s in name.split("/")):
                return self.send_error(404)
            shard = package.index["shards"].get(name)
            file = package.root / name
            if not shard and not file.is_file():
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Length", str(shard["size"] if shard else file.stat().st_size))
            self.send_header("Content-Type", "application/json" if name.endswith(".json") else "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            if head:
                return
            if shard:
                for data in package.contents(shard):
                    self.wfile.write(data)
            else:
                with file.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile)

        def do_HEAD(self):
            self.serve_file(True)

        def do_GET(self):
            self.serve_file(False)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Serving experimental model at http://127.0.0.1:{server.server_port}{MODEL_PREFIX}", flush=True)
    server.serve_forever()


def unpack(package, dest):
    # A full disk restore needs the same space as the original ONNX directory.
    if dest.exists():
        raise FileExistsError(f"Choose a new restore directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "model"
        shutil.copytree(package.root, stage, ignore=shutil.ignore_patterns("weights.bin", "index.json"))
        for name, shard in package.index["shards"].items():
            with (stage / name).open("wb") as target:
                for data in package.contents(shard):
                    target.write(data)
                if target.tell() != shard["size"]:
                    raise ValueError(f"Shard size mismatch: {name}")
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pack")
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    s = commands.add_parser("serve")
    s.add_argument("package", type=Path)
    s.add_argument("--port", type=int, default=8924)
    u = commands.add_parser("unpack")
    u.add_argument("package", type=Path)
    u.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.source.resolve(), args.destination.resolve())
    elif args.command == "serve":
        serve(Package(args.package.resolve()), args.port)
    else:
        unpack(Package(args.package.resolve()), args.destination.resolve())


if __name__ == "__main__":
    main()
