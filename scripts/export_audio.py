"""Export the Haru frame encoder, frame decoder and MeanFlow head for WebGPU.

Point PYTHONPATH at the pinned Haru source's haru/ directory. Only the weights
for the component being converted are brought into memory. No inference server
is required by the output.
"""
import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from haru.config import HaruConfig
from haru.models import meanflow_head, vibevoice_codec as codec


def rms(x, eps):
    # Keep the reduction in float32, including on devices with native FP16.
    values = x.float()
    return (values * (values.square().mean(dim=-1, keepdim=True) + eps).rsqrt()).to(x.dtype)


def convolution(layer, x, state):
    # Represent temporal convolution as a height-one 2D convolution, including
    # depthwise blocks. All live frames are aligned to the codec stride.
    joined = torch.cat([state, x], dim=2)
    y = F.conv2d(joined.unsqueeze(2), layer.weight.unsqueeze(2), layer.bias,
                 stride=(1, layer.stride), groups=layer.groups)
    return y.squeeze(2), joined[:, :, -layer.context:]


def transposed_convolution(layer, x, state):
    # The kernel spans exactly two strides. Each input step contributes to
    # its output block and the following block. Split a GEMM into both halves
    # to avoid browser-specific ConvTranspose kernels.
    batch, channels, steps = x.shape
    width = layer.stride
    weights = layer.weight.reshape(channels, -1)
    blocks = (x.transpose(1, 2) @ weights).reshape(batch, steps, layer.out_channels, 2 * width)
    left, right = blocks.split(width, dim=-1)
    if steps == 1:
        overlap = state[:, None]
    else:
        overlap = torch.cat([state[:, None], right[:, :-1]], dim=1)
    y = (left + overlap).transpose(1, 2).reshape(batch, layer.out_channels, steps * width)
    return y + layer.bias[:, None], right[:, -1]


class CodecFrame(nn.Module):
    def __init__(self, network, encode):
        super().__init__()
        self.network = network
        self.encode = encode

    def forward(self, value, *states):
        if self.encode:
            output, states = self.network(value.half().reshape(1, 1, -1), states)
            return output.reshape(1, -1).float(), *states
        output, states = self.network(value.half().reshape(1, 1, -1), states)
        return output.float().clamp(-1, 1), *states


def flow_layer(layer, x, condition):
    # The original BF16 head reaches residual magnitudes above 1e7. Keep that
    # path in float32 and scale the FFN product before its FP16 down projection.
    shift, scale, gate = layer.ada(condition).float().chunk(3, dim=-1)
    h = rms(x.float(), layer.eps) * layer.norm.weight.float()
    h = (h * (1 + scale) + shift).half()
    gated = F.silu(layer.ffn.gate_proj(h).float()) * layer.ffn.up_proj(h).float()
    magnitude = gated.abs().amax().clamp_min(1.0)
    projected = layer.ffn.down_proj((gated / magnitude).half()).float() * magnitude
    return x.float() + gate * projected


def flow_final(layer, x, condition):
    shift, scale = layer.ada(condition).float().chunk(2, dim=-1)
    h = rms(x.float(), layer.eps) * (1 + scale) + shift
    return layer.proj(h.half()).float()


class AudioHead(nn.Module):
    def __init__(self, head, scale, bias):
        super().__init__()
        self.head = head
        self.register_buffer("scale", scale.float())
        self.register_buffer("bias", bias.float())

    def forward(self, hidden, noise, guidance):
        z = self.head.sample(hidden.half(), noise.half(), guidance)
        return z.float() / self.scale - self.bias


def load_part(network, checkpoint, prefix):
    values = {name: checkpoint.get_tensor(prefix + name).half() for name in network.state_dict()}
    network.load_state_dict(values, assign=True)
    return network.eval().requires_grad_(False)


def save_graph(model, args, inputs, outputs, dest):
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        temp = Path(work)
        torch.onnx.export(model, args, temp / "raw.onnx", input_names=inputs, output_names=outputs,
                          dynamo=False, opset_version=17)
        graph = onnx.load(temp / "raw.onnx")
        # Inference requires the named initializer file next to the graph.
        data_name = dest.name + "_data"
        onnx.save_model(graph, temp / dest.name, save_as_external_data=True,
                        all_tensors_to_one_file=True, location=data_name, size_threshold=1024)
        onnx.checker.check_model(str(temp / dest.name))
        (temp / data_name).chmod(0o644)
        (temp / data_name).replace(dest.with_name(data_name))
        (temp / dest.name).replace(dest)
    print(f"Exported {dest.name}", flush=True)


def export(checkpoint_dir, output, head_only=False):
    cfg = HaruConfig.from_file(checkpoint_dir / "config.json")
    output.mkdir(parents=True, exist_ok=True)
    metrics = {"latentStd": cfg.codec.latent_std, "shards": {"encoder": 1, "decoder": 1, "head": 1}}
    with safe_open(checkpoint_dir / "model.safetensors", framework="pt") as weights:
        for name, cls in [("encoder", codec.Encoder), ("decoder", codec.Decoder)]:
            if head_only:
                continue
            with torch.device("meta"):
                network = cls(cfg.codec)
            network = load_part(network, weights, "codec." + name + ".")
            encode = name == "encoder"
            states = network.init_state(1)
            metrics[name] = [list(s.shape) for s in states]
            if encode:
                # Upstream uses the settled mean of sixteen silence frames,
                # without sampling, for the initial speaker/listener room tone.
                stream = states
                silence = torch.zeros(1, 1, cfg.frame_samples, dtype=torch.float16)
                for _ in range(16):
                    mean, stream = network(silence, stream)
                metrics["silence"] = mean.float().flatten().tolist()
                assert np.isfinite(metrics["silence"]).all()
            frame = CodecFrame(network, encode)
            example = torch.zeros(1, cfg.frame_samples if encode else cfg.latent_dim)
            with (patch.object(codec.CausalConv1d, "forward", convolution),
                  patch.object(codec.CausalConvTranspose1d, "forward", transposed_convolution),
                  patch.object(codec.RMSNorm, "forward", lambda self, x: rms(x, self.eps) * self.weight)):
                save_graph(frame, (example, *states),
                           ["audio" if encode else "latent", *[f"state_{i}" for i in range(len(states))]],
                           ["mean" if encode else "audio", *[f"next_{i}" for i in range(len(states))]],
                           output / f"{name}.onnx")
            del frame, network, states
        # Frequencies are computed buffers, not checkpoint tensors.
        head = load_part(meanflow_head.MeanFlowHead(cfg.head), weights, "head.")
        wrapper = AudioHead(head, weights.get_tensor("latent_scale"), weights.get_tensor("latent_bias"))
        with (patch.object(meanflow_head.HeadLayer, "forward", flow_layer),
              patch.object(meanflow_head.FinalLayer, "forward", flow_final)):
            save_graph(wrapper, (torch.zeros(1, cfg.hidden_size), torch.zeros(1, cfg.latent_dim), torch.tensor([1.5])),
                       ["hidden", "noise", "guidance"], ["latent"], output / "head.onnx")
    if not head_only:
        (output / "audio.json").write_text(json.dumps(metrics, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--head-only", action="store_true", help="Rebuild only the audio head")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with torch.inference_mode():
        export(args.checkpoint, args.output, args.head_only)
