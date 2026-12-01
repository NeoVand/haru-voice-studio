# How small can Haru Voice Studio get?

## Public results on December 1, 2026

I found no public trained Haru with a complete speech-to-speech download under 1 GB. I checked the upstream model tree, Hub repositories named for Haru, and native implementations on GitHub. The comparison counts both directions of the codec, speech generation and the language model. Sizes use decimal GB. [Haru model tree](https://huggingface.co/higurashi-ai/Haru-4B#model-tree-for-higurashi-aiharu-4b)

| Release | Weight files | Evidence from the publisher |
| --- | ---: | --- |
| [Kenzan PinGrid](https://huggingface.co/kabcnd/Kenzan-Haru-4B-PinGrid-GGUF/tree/main) | 4.085 GB | Smallest complete weight set I found. The language file is 2,877,122,112 bytes and the audio file adds 1,207,807,190. Published text benchmarks and audio-weight reconstruction scores leave conversational quality open. |
| [speech.cpp Q4_K](https://huggingface.co/sakasegawa/Haru-4B-GGUF) | 4.523 GB | The authors report that the M5 runs Q4_K faster than Q8_0, but Q4_K generates punctuation and stray characters in a case where Q8_0 produces sentences. |
| [Selective 5/6/8-bit MLX](https://huggingface.co/groxaxo/Haru-4B-MLX-oQ5-Selective) | 6.074 GB | Tested on English and Spanish conversations. Against Q8 on the publisher's M5, median frame time improved from 63 to 59 ms while p95 rose from 66 to 73 ms. |

## The size budget

I counted the 1,022 tensors in the original BF16 checkpoint header. Its language backbone holds 4,205,751,296 values, the codec 687,392,001, the MeanFlow head 363,407,360, and the two audio projectors 13,450,240 combined. Two scalar buffers bring the total to **5,270,000,899**. The original stores the tied vocabulary table once. [Pinned source checkpoint](https://huggingface.co/higurashi-ai/Haru-4B/tree/8d6e83bcd3701a76fc27a764965665da1df7da78)

| Hypothetical layout across the entire original checkpoint | Size before scales, tokenizer and graphs |
| --- | ---: |
| Ideal dense three-symbol coding at log₂(3) bits per value | 1.044 GB |
| Five trits per byte | 1.054 GB |
| Two-bit slots suitable for the WebGPU matrix kernel | 1.318 GB |

At five trits per byte with one FP16 scale per 128 values, weights and scales reach about **1.136 GB**. An average below **1.518 bits per original value** is necessary even to fit weights alone in a decimal GB. Trained sparsity or entropy coding could change that average. Decompression and the GPU representation have separate memory and latency costs. A binary GiB is 1,073,741,824 bytes, so the ideal dense codes would just fit before overhead.

There is also a lossless saving in the 7,753,623,636-byte browser export. I compared the tied input and output vocabulary tensors in the two ONNX graphs. Their codes, scales and zero points contain **735,027,200 identical bytes**. The studio now downloads the 635,699,200-byte codes file once and serves it to both graphs from browser storage. This brings a clean cached-mode download to **7.118 GB**, with exactly the same weights and arithmetic. Another 99,328,000 duplicate bytes sit inside two larger files and could be removed by repackaging. The direct streaming fallback can still transfer the full export.

## A real ternary browser experiment

The experimental exporter fits one scale and the three values −1, 0, +1 to each group of 32 dequantized Q8 weights in all 96 backbone feed-forward projections. It emits packed two-bit ONNX `MatMulNBits` operators. I verified that all 2,264,924,160 target weights use the three allowed codes and that the 696 remaining backbone initializers match the baseline. This tests direct post-training conversion. Calibration, retraining and distillation could produce different results. [Exporter](../scripts/quantize_ternary_mlp.py)

One end-to-end comparison replayed the same synthesized English microphone question and voice reference in hardware Chromium 159 on a 32 GB Apple M4. Both runs used seed 123, the same persona and 120 output frames (16 seconds). The evaluator verified the backbone graph hash and file routing. Latency covers 109 warm microphone-to-output worker steps after discarding startup and the first ten steps. Total file sizes below count the full exported assets before network-cache sharing. [Evaluation CLI](../scripts/compare_models.ts)

| | Q8 baseline | Ternary MLP |
| --- | ---: | ---: |
| Model assets | 7.754 GB | 5.981 GB |
| Warm p50 / p95 | 202.6 / 287.3 ms | 181.2 / 245.6 ms |
| Warm steps exceeding 133.3 ms | 109 / 109 | 109 / 109 |
| Model's own text | “Hi, I'm Haru. Can you hear me? What is your name?” | Empty |
| Independent Whisper base.en transcript of generated PCM | “Hi, I'm Haro. Can you hear me? What is your name?” | “I'm not sure.” |

The ternary export was smaller and its median frame took 10.6% less time in this run. The output no longer matched the baseline's spoken reply or text stream. This single English replay is a regression case. It does not establish average quality or a speed ranking across hardware. The baseline takes longer here than the earlier 25-frame timing in the README. The workload and system conditions differ. [Listen to the original](../static/haru-example.mp3) · [Listen to the ternary candidate](ternary-mlp-reply.mp3)

To reproduce with a local browser export and your own mono recordings, use a new destination for the candidate. A voice reference should be 3–180 seconds long. The optional trace output includes the measured model signals used in the studio.

```sh
uv run --no-project --with numpy --with onnx python scripts/quantize_ternary_mlp.py static/models/haru-4b /tmp/haru-ternary
node scripts/compare_models.ts --input question.wav --reference voice.wav --frames 120 --seed 123 --trace --out /tmp/haru-comparison --model A=static/models/haru-4b --model B=/tmp/haru-ternary
```

## A student with a budget below 1 GB

A plausible target uses the 752.4M-parameter **text** portion of Qwen3.5-0.8B-Base. Its hidden width is 1,024. This configuration can keep Haru's tokenizer, all 248,320 vocabulary rows, its 64-dimensional audio latents, one-step speech generation and the 7.5 Hz frame rate. The smaller backbone needs training to handle Haru's audio streams. [Qwen configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/main/config.json) · [Haru architecture](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/models/haru.py) · [MeanFlow head](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/models/meanflow_head.py)

| Proposed item | Decimal MB |
| --- | ---: |
| Q4 text backbone, tied embedding stored once | 376.2 |
| Original-size causal codec at Q4 | 343.7 |
| Four-layer speech head and both audio projectors at width 1,024, FP16 | 122.2 |
| One FP16 scale per 32 quantized values | 90.0 |
| Current tokenizer | 20.0 |
| Optional four-bit zero point per group | 22.5 |

That estimates **952–975 MB** before graph overhead, padding, and tensors kept at higher precision. The codec is the critical unknown. Keeping it at Q8 adds roughly 344 MB in raw codes alone. A high-fidelity codec at Q4 and efficient causal convolution on WebGPU both need to be demonstrated. I would test codec-only encoding and decoding on held-out speech first. If that misses the quality or latency target, use a smaller distilled codec or move bits to its sensitive layers and recover the space elsewhere.

### Fine-tuning and distillation

1. **Build a duplex calibration and validation set.** Use speaker-separated conversations, retaining their synchronized silences, interruptions and overlapping speech. Resample both channels to 24 kHz and preserve Haru's 3,200-sample frames. Hold out speakers and sessions. The 280-hour English otoSpeech release is a possible pilot, with CC BY 4.0 terms and access by request. Preserving all nine supported languages requires validation and training coverage beyond English. [otoSpeech](https://www.oto.earth/datasets/english) · [Haru training description](https://blog.higurashi.ai/melte/haru4b/)
2. **Distill the full-precision student first.** Freeze Haru's original codec and cache separate user/assistant latents. Feed the teacher and student the same character card, voice prefix, aligned text, and two audio streams. Predict the following frame. Train the smaller backbone, audio projections and head with next-token cross-entropy, teacher-logit distillation and a loss matching the teacher's next audio latent for identical noise and guidance. Keep silence and speech-onset tokens in the training examples. A LoRA pass on the original checkpoint can adapt behavior, but loading the adapter still requires the underlying weights. Higurashi publishes the inference code and describes its training stages. Its article lists release of the official trainer as future work. [Haru PyTorch model](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/models/haru.py) · [Upstream training description](https://blog.higurashi.ai/melte/haru4b/)
3. **Introduce low precision while training.** Start with groupwise Q4 and compare against the unquantized student. Try ternary weights in selected linear layers with learnable scales and higher-precision master weights. Use real duplex activation traces. The PyTorch inference session and MeanFlow sampling helper disable gradients. Train through the backbone and head's differentiable velocity function, using the teacher's frozen sampling path for targets. ParetoQ supplies a public low-bit training implementation, and Minitron provides a precedent for producing smaller language backbones by pruning and distillation. Both need adaptation to Haru's audio objectives. [ParetoQ](https://github.com/facebookresearch/ParetoQ) · [Minitron paper](https://arxiv.org/abs/2407.14679) · [MeanFlow implementation](https://github.com/higurashi-ai/Haru/blob/main/haru/haru/models/meanflow_head.py)
4. **Use a paired release test.** Replay identical microphone frames, speaker references, prompts and seeds. Compare answer relevance, independent transcription of generated audio, blinded voice preference, time to first voiced reply, interruption handling, warm p50/p95 frame time, missed 133 ms deadlines and peak GPU memory. Test long conversations and multiple browsers/hardware. A Haru-specific GPTQ pilot improved server frame-exchange p95 while delaying the model's acoustic response by 400 ms. [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) · [Haru GPTQ pilot](https://huggingface.co/Twu31/Haru-4B-MLP-GPTQ-W4A16-G32-Lab)
