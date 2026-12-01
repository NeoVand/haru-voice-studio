# Training targets from the browser teacher

The teacher exporter replays a microphone recording and a voice reference through the local five-graph WebGPU model. It stores one supervised example for each 3,200-sample step (7.5 steps per second). This provides a way to train a smaller language backbone and speech head against the same model that runs in the studio. [Exporter](../scripts/export_teacher.ts) · [Research worker](../scripts/teacher-worker.ts)

Prepare the local weights as described in the README, install Playwright Chromium, and supply two mono WAVs. The reference should be 3–180 seconds long. The output path must be new and its parent directory must exist.

```sh
node scripts/export_teacher.ts --input question.wav --reference voice-reference.wav --frames 120 --seed 123 --out teacher-session.json
```

## Feeding a student

Read the session in temporal order. At the first step, feed the full `context` array to condition the student's recurrent state on the character card and voice. On later steps, feed the one new context row. It contains the previous assistant token, previous assistant speech latent and current microphone latent. A null latent means its stream mask is zero. The exporter checks every live row against the preceding assistant target. The first emitted frame precedes the first live microphone block.

Each step has three teacher targets.

- `sampledId` is the actual emitted vocabulary ID. Retain the speech-stream timing symbols PAD (248076) and EOP (248071) alongside ordinary text.
- `soft` contains the top 32 vocabulary IDs, their probabilities under the **full** vocabulary softmax at temperature 1, and the remaining probability mass. These probabilities use the dedicated PAD/EOP logits before applying sampling temperature, top-k, DRY or speech-onset bias. For distillation, compute student probabilities over the complete vocabulary and gather the same 32 IDs. Treat the remaining student mass as a 33rd class when calculating cross-entropy. Renormalizing only the top 32 discards the teacher's uncertainty.
- `targetAudio` is the 64-dimensional latent passed to the speech decoder. Condition the student's speech head on its own final hidden state, the saved 64-dimensional `noise` and `guidance`, then compare its prediction with `targetAudio` using mean squared error. This supervises the head's sampled output. Intermediate MeanFlow velocity predictions and codec training targets would require other supervision.

Use the current targets only in the loss. Teacher-forced inputs at the next step may use this step's sampled token and audio latent. The output records the full settings, browser version and SHA-256 digests of the input WAVs and each model asset. Split a larger collection by speaker and conversation before training. A new seed or frame window from the same recording belongs to the same split.

## Pilot measurement

With the Q8 language backbone and original audio weights on an M4 in Chromium 159, one 120-frame English replay produced 788,976 bytes of JSON. It contains 106 conditioning positions, 119 microphone-conditioned steps, and 120 target latents and token distributions. Haru emitted 98 PAD tokens, one EOP, and 21 text tokens. The largest probability mass outside the top 32 was 4.72%. The teacher's reply began “Hello, my name is Haru. I am from Japan.” This run establishes that the supervision is available. Measuring a student's quality requires a trained checkpoint and held-out conversations.

A second export replayed the recorded question, voice and seed used for the 998 MB prototype comparison. Against the previously recorded baseline, all 120 sampled token IDs, all 7,680 generated latent values and all 7,616 live input latent values matched exactly. Keep this second recording reserved for regression checks if using it to measure a candidate.
