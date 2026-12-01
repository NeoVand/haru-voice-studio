# Haru at 998,082,670 bytes

A complete mixed one-bit/two-bit checkpoint fits under one decimal GB and executes all five speech-to-speech graphs. In a fixed English conversation, the generated text repeated unrelated tokens, and 76.85% of the audio samples reached within one PCM count of full scale. Keep the checkpoint for compression research. The app should continue serving the higher-precision model.

## What fits

| Component | Bytes |
| --- | ---: |
| Packed weights, group scales and original small tensors | 976,683,392 |
| Index describing all 1,342 external initializer placements | 62,925 |
| Vocabulary tokenizer JSON | 19,989,325 |
| Five ONNX graphs, configuration, tokenizer metadata and licenses | 1,347,028 |
| **Complete package** | **998,082,670** |

The original local export occupies 7,753,643,809 bytes. The packer verifies that Haru's input and output vocabularies contain the same weights, scales and zero points before storing that table once. It stores 3,093,299,200 weights as one-bit signs, 2,175,123,456 weights at two bits, and 1,558,272 values in their original types. Each quantized group of 256 weights has an FP16 scale. The two-bit vocabulary, speech networks, projectors and selected attention/recurrent matrices use four values with magnitudes in the ratio 39:127. Smaller recurrent and attention matrices get two bits first within a fixed size budget. All vocabulary rows and model layers are present. This experiment uses direct weight quantization without calibration or training. [Packer and decoder](../scripts/one_gb_haru.py)

## Fixed voice replay

Hardware Chromium 159 on Apple M4/Metal ran the ordinary Transformers.js/WebGPU worker for 120 frames with seed 123. The reference and microphone input SHA-256 hashes match a previously recorded control. Both outputs contain 384,000 samples at 24 kHz. The candidate adapter reconstructed the declared external tensors directly from the package in memory. The HTTP log and evaluator recorded requests for all 25 runtime files.

| Measurement | Q8 backbone / FP16 speech control | 998 MB candidate |
| --- | --- | --- |
| Generated text | “Hi, I'm Haru. Can you hear me? What is your name?” | Repeated “ご”, “bore”, and unrelated fragments |
| Independent Whisper-base.en transcription | “Hi, I'm Haro. Can you hear me? What is your name?” | “the” |
| PCM RMS, normalized to full scale | 0.053 | 0.915 |
| PCM samples with absolute value ≥32,766 | 0% | 76.85% |

Candidate warm step times were 135.2 ms median and 164.2 ms p95. Of 109 warm steps, 66 exceeded the 133.3 ms frame interval. The adapter expands arrays into standard Q8 or FP16 tensors before execution, so these timings describe ordinary WebGPU kernels. The compact package currently has no native packed browser kernel. This replay is sufficient to reject this candidate for voice chat. It does not measure multilingual quality or establish the performance of models trained at low precision.

## Reproduce

Use the prepared baseline ONNX export, a new output directory, and a Python environment with NumPy and ONNX. The physical restore takes approximately 7.75 GB of additional disk space. The local HTTP adapter can stream the same restored tensors from the 998 MB package without storing that copy.

```sh
uv run --no-project --with numpy --with onnx python scripts/one_gb_haru.py pack static/models/haru-4b /tmp/haru-onegb
uv run --no-project --with numpy python scripts/one_gb_haru.py unpack /tmp/haru-onegb /tmp/haru-onegb-expanded
node scripts/compare_models.ts --input question.wav --reference voice-reference.wav --frames 120 --seed 123 --out /tmp/haru-eval --model control=static/models/haru-4b --model onegb=/tmp/haru-onegb-expanded
```

To inspect the reconstructed files directly, the command below serves them at `http://127.0.0.1:8924/models/haru-4b/`. Model serving reads only the compact package. Its HTTP responses use the original expanded tensor layouts. The SHA-256 digest of this experiment’s `weights.bin` is `34b84e8c4f107323e46873c94bc3c86f1d5d708bd9fdee553ee5ce062ca967bf`.

```sh
uv run --no-project --with numpy python scripts/one_gb_haru.py serve /tmp/haru-onegb
```

## Public releases and the next experiment

On December 1, 2026, searches of the Hugging Face Hub and GitHub turned up no independently published, working full-duplex Haru below 1 GB. The smallest complete published weight combination I found was Kenzan’s 2,877,122,112-byte M6-16G backbone plus its required 1,207,807,190-byte audio sidecar, or 4,084,929,302 bytes. The Marlin W4A16 release has 5,469,926,070 bytes of safetensors alone. Neither format runs through the current browser worker. [Kenzan file tree](https://huggingface.co/kabcnd/Kenzan-Haru-4B-PinGrid-GGUF/tree/main) · [Marlin file tree](https://huggingface.co/afanasjev/Haru-4B-W4A16-Marlin/tree/main)

For this target, a smaller backbone trained on the teacher’s synchronized text and audio predictions leaves room to keep four bits in the speech networks. The existing 952–975 MB student budget is an architecture estimate awaiting training and measurement. OneBit and QuIP# provide precedents for training-aware or codebook-based low-bit language models. Applying either to Haru would need speech-specific training and the same held-out duplex tests. [Haru student budget and training objectives](haru-compression.md#a-student-with-a-budget-below-1-gb) · [OneBit](https://arxiv.org/abs/2402.11295) · [QuIP#](https://arxiv.org/abs/2402.04396)
