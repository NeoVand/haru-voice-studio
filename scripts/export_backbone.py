"""Export Haru's own Qwen weights into the browser-tested Qwen3.5 WebGPU graph.

Run with Python, numpy, and onnx. The source is a local directory containing the
original Haru model.safetensors. Only graph topology is taken from ONNX Community.
No parameters from the vanilla Qwen model are retained.
"""

import argparse
import json
import mmap
import re
import struct
import tempfile
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

CHECKPOINT = "8d6e83bcd3701a76fc27a764965665da1df7da78"
GRAPH_REV = "bb072268d0912bdc5cf4f41c8c6f53a03fd68624"
HUB = "https://huggingface.co"
PAD, EOP = 248076, 248071


class Weights:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.start = 8 + struct.unpack("<Q", self.mm[:8])[0]
        self.meta = json.loads(self.mm[8 : self.start])

    def tensor(self, name, rows=None):
        t = self.meta[name]
        dtype = {"BF16": "<u2", "F32": "<f4"}[t["dtype"]]
        a = np.ndarray(
            t["shape"],
            dtype=dtype,
            buffer=self.mm,
            offset=self.start + t["data_offsets"][0],
        )
        if rows is not None:
            a = a[rows]
        return (a.astype("uint32") << 16).view("float32") if t["dtype"] == "BF16" else a


class Shards:
    """Keep graph protobufs tiny and every file below browser ArrayBuffer limits."""

    def __init__(self, output, name):
        self.path = output / f"{name}.onnx"
        self.file = None
        self.count = 0

    def reserve(self, name, shape, dtype):
        length = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if self.file is None or self.file.tell() + length >= 512 * 1024**2:
            if self.file:
                self.file.close()
            suffix = f"_{self.count}" if self.count else ""
            self.file = open(str(self.path) + "_data" + suffix, "wb")  # noqa: SIM115 - closed on rotation or finish
            self.count += 1
        offset = (self.file.tell() + 63) & ~63
        self.file.seek(offset)
        t = T(
            name=name,
            data_type=h.np_dtype_to_tensor_dtype(np.dtype(dtype)),
            dims=shape,
            data_location=T.EXTERNAL,
        )
        for key, val in [
            ("location", Path(self.file.name).name),
            ("offset", offset),
            ("length", length),
        ]:
            t.external_data.add(key=key, value=str(val))
        return t

    def put(self, name, array):
        array = np.ascontiguousarray(array)
        t = self.reserve(name, array.shape, array.dtype)
        self.file.write(array)
        return t

    def finish(self, model):
        self.file.close()
        self.path.write_bytes(model.SerializeToString())
        # ONNX Runtime implements optional fused normalization operators in the
        # standard domain. The portable ONNX checker does not register them.


def packed_block(weights, scale_dtype):
    # ONNX MatMulNBits and GatherBlockQuantized use one affine scale and
    # zero point per 32 adjacent input-channel weights. Q8 stores one byte per weight.
    block = weights.reshape(weights.shape[0], -1, 32)
    lo = np.minimum(0, block.min(axis=2))
    hi = np.maximum(0, block.max(axis=2))
    scales = ((hi - lo) / 255).astype(scale_dtype)
    scales[scales == 0] = 1
    zp = np.clip(np.rint(-lo / scales), 0, 255).astype("uint8")
    q = np.clip(np.rint(block / scales[:, :, None]) + zp[:, :, None], 0, 255).astype(
        "uint8"
    )
    return q, scales, zp


def source_name(name):
    if name.startswith(("lm_head_", "model_embed_tokens_")):
        return "lm.embed_tokens.weight"
    match = re.fullmatch(
        r"model_layers_(\d+)_(attn|gdn|mlp)_(\w+)_MatMul_weight_.*", name
    )
    if match:
        layer, module, proj = match.groups()
        module = {"attn": "self_attn", "gdn": "linear_attn", "mlp": "mlp"}[module]
        return f"lm.layers.{layer}.{module}.{proj}.weight"
    if name.startswith("model.layers.32.final_norm"):
        return "lm.norm.weight"
    return (
        name.replace("model.", "lm.", 1)
        .replace(".gdn.", ".linear_attn.")
        .replace(".attn.", ".self_attn.")
        .replace("_norm.layernorm.", "_norm.")
        .replace("weight_3d", "weight")
        .replace("A_neg_exp", "A_log")
    )


def rewrite_parameters(model, weights, shards):
    params = model.graph.initializer
    group = {}
    for i, p in enumerate(params):
        if p.name.startswith("/model/constants/") or p.name == "model.inv_freq":
            assert not p.external_data
            continue
        key = source_name(p.name)
        assert key in weights.meta, (key, p.name)
        if p.name.endswith(("_quant", "_scales", "_zp")):
            group.setdefault(key, []).append(i)
            continue
        value = weights.tensor(key)
        if key.endswith(".A_log"):
            value = -np.exp(value)
        elif key.endswith("norm.weight") and ".linear_attn.norm." not in key:
            # HF Qwen3.5 RMSNorm stores (gamma - 1). Its gated delta norm stores gamma.
            value = 1 + value
        value = value.reshape(p.dims).astype(h.tensor_dtype_to_np_dtype(p.data_type))
        p.CopyFrom(shards.put(p.name, value))
    for key, indices in group.items():
        assert len(indices) == 3
        # Bound working memory even for the 248,320 x 2,560 tied vocabulary table.
        # Reserve all three offsets in each shard before writing row blocks in place.
        with ExitStack() as files:
            handles = []
            for i in indices:
                p = params[i]
                t = shards.reserve(
                    p.name, list(p.dims), h.tensor_dtype_to_np_dtype(p.data_type)
                )
                offset = shards.file.tell()
                size = int(next(x.value for x in t.external_data if x.key == "length"))
                shards.file.seek(offset + size - 1)
                shards.file.write(b"\0")
                shards.file.flush()
                handles.append(
                    files.enter_context(open(shards.file.name, "r+b", buffering=0))
                )
                handles[-1].seek(offset)
                p.CopyFrom(t)
            rows = weights.meta[key]["shape"][0]
            for row in range(0, rows, 512):
                arrays = packed_block(
                    weights.tensor(key, slice(row, row + 512)),
                    h.tensor_dtype_to_np_dtype(params[indices[1]].data_type),
                )
                for file, block, index in zip(handles, arrays, indices, strict=True):
                    expected = int(np.prod(params[index].dims[1:]))
                    assert block[0].size == expected, (
                        key,
                        block.shape,
                        params[index].dims,
                    )
                    file.write(np.ascontiguousarray(block))


def tinfo(name, dtype, dims):
    return h.make_tensor_value_info(name, dtype, dims)


def export_backbone(model, weights, out):
    shards = Shards(out, "backbone")
    g = model.graph
    rewrite_parameters(model, weights, shards)
    # Decode only the last prompt position's text. Preserve the same hidden
    # vector for the audio head, and unquantized, float32 PAD/EOP decisions.
    matmul = onnx.NodeProto.FromString(g.node[-1].SerializeToString())
    # The fused template slices hidden states using num_logits_to_keep. Haru
    # consumes exactly one final position for both heads, even during prefill.
    slice_node = g.node[-2]
    assert slice_node.op_type == "Slice" and g.input[3].name == "num_logits_to_keep"
    hidden_sequence = slice_node.input[0]
    del g.node[-4:]
    del g.input[3]
    g.initializer.append(nh.from_array(np.array(-1, dtype="int64"), "last_index"))
    g.node.append(
        h.make_node("Gather", [hidden_sequence, "last_index"], ["last_hidden"], axis=1)
    )
    matmul.input[0] = "last_hidden"
    matmul.output[0] = "last_logits"
    g.node.extend(
        [
            matmul,
            h.make_node("Cast", ["last_hidden"], ["hidden"], to=T.FLOAT),
            h.make_node("Cast", ["last_logits"], ["logits"], to=T.FLOAT),
        ]
    )
    exact = weights.tensor("lm.embed_tokens.weight", [PAD, EOP]).T
    g.initializer.append(shards.put("stream_weights", exact))
    g.node.append(
        h.make_node("MatMul", ["hidden", "stream_weights"], ["stream_logits"])
    )
    g.output[0].CopyFrom(tinfo("logits", T.FLOAT, [1, 248320]))
    g.output.extend(
        [tinfo("hidden", T.FLOAT, [1, 2560]), tinfo("stream_logits", T.FLOAT, [1, 2])]
    )
    shards.finish(model)
    return shards.count


def export_embed(model, weights, out):
    shards = Shards(out, "embed")
    g = model.graph
    rewrite_parameters(model, weights, shards)
    node = g.node[-1]
    node.output[0] = "text"
    g.initializer.extend(
        [
            nh.from_array(
                np.array(weights.tensor("latent_bias"), dtype="float32"), "latent_bias"
            ),
            nh.from_array(
                np.array(weights.tensor("latent_scale"), dtype="float32"),
                "latent_scale",
            ),
        ]
    )
    base = "text"
    for channel in ["model", "user"]:
        g.input.extend(
            [
                tinfo(channel, T.FLOAT, [1, "sequence_length", 64]),
                tinfo(channel + "_mask", T.FLOAT, [1, "sequence_length", 1]),
            ]
        )
        prefix = f"{channel}_audio_proj."

        def op(kind, ins, suffix, channel=channel, **attrs):
            name = channel + "_" + suffix
            g.node.append(h.make_node(kind, ins, [name], **attrs))
            return name

        x = op("Add", [channel, "latent_bias"], "biased")
        x = op("Mul", [x, "latent_scale"], "scaled")
        for j in [1, 2]:
            fc = f"fc{j}"
            w = weights.tensor(prefix + fc + ".weight").T.astype("float16")
            wname = channel + "_" + fc
            g.initializer.append(shards.put(wname, w))
            g.initializer.append(
                shards.put(
                    wname + "_bias",
                    weights.tensor(prefix + fc + ".bias").astype("float16"),
                )
            )
            x = op("Cast", [x], fc + "_input", to=T.FLOAT16)
            x = op("MatMul", [x, wname], fc + "_matmul")
            x = op("Add", [x, wname + "_bias"], fc + "_out")
            x = op("Cast", [x], fc + "_float", to=T.FLOAT)
            if j == 1:
                n = channel + "_norm"
                g.initializer.append(
                    shards.put(n, weights.tensor(prefix + "norm.weight"))
                )
                axes, eps = channel + "_axis", channel + "_eps"
                g.initializer.extend(
                    [
                        nh.from_array(np.array([-1], dtype="int64"), axes),
                        nh.from_array(np.array(1.0e-6, dtype="float32"), eps),
                    ]
                )
                xx = op("Mul", [x, x], "square")
                mean = op("ReduceMean", [xx, axes], "mean", keepdims=1)
                stdev = op("Sqrt", [op("Add", [mean, eps], "variance")], "stdev")
                x = op("Mul", [op("Div", [x, stdev], "normed"), n], "normalized")
        x = op("Mul", [x, channel + "_mask"], "masked")
        base = op("Add", [base, x], "sum")
    g.node.append(h.make_node("Identity", [base], ["inputs_embeds"]))
    shards.finish(model)
    return shards.count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Directory containing model.safetensors"
    )
    parser.add_argument(
        "output", type=Path, help="Browser model directory, e.g. static/models/haru-4b"
    )
    args = parser.parse_args()
    weights = Weights(args.checkpoint / "model.safetensors")
    out = args.output / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    src = f"{HUB}/higurashi-ai/Haru-4B/resolve/{CHECKPOINT}/"
    for name in ["tokenizer.json", "tokenizer_config.json", "config.json"]:
        urllib.request.urlretrieve(src + name, args.output / name)
    graphs = {}
    for name, graph, convert in [
        ("embed", "embed_tokens", export_embed),
        ("backbone", "decoder_model_merged", export_backbone),
    ]:
        url = f"{HUB}/onnx-community/Qwen3.5-4B-ONNX-OPT/resolve/{GRAPH_REV}/onnx/{graph}_quantized.onnx"
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "template.onnx"
            urllib.request.urlretrieve(url, file)
            print(f"Converting {name}", flush=True)
            graphs[name] = convert(
                onnx.load(file, load_external_data=False), weights, out
            )
    (out / "backbone.json").write_text(json.dumps(graphs) + "\n")


if __name__ == "__main__":
    main()
