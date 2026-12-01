# Haru Voice Studio

[Open Haru](https://neovand.github.io/haru-voice-studio/) and select **Start session**. A fresh installation downloads **6.03 GB** from Hugging Face and caches 7.12 GB of model files in browser storage. The default restores the original model weights exactly. Under **Settings → Voice**, the experimental **4-bit speech codec** reduces the first download to **5.44 GB**. Switching from the original to the experimental codec downloads only its two replacement shards, totaling **398 MB**, when the shared files are cached. The experimental codec can change Haru’s reply and voice. Clearing site data removes the cache. A browser without persistent storage can stream the model again on each visit and may fetch the tied vocabulary twice. [Published model downloads](https://huggingface.co/mohsenvand/Haru-4B-ONNX/tree/62b6995ce4d24695129077d7f3177fd2f59237bf/transport)

Haru-4B listens and speaks in your browser using SvelteKit, Transformers.js and WebGPU. Microphone audio, reference clips and generated speech stay on your device. Use a browser with hardware acceleration and a WebGPU adapter that supports `shader-f16`. The GPU needs memory for the model weights and working state. Headphones help keep Haru's voice out of the microphone.

## Run locally

Use Node.js 26 and pnpm. To serve the model and app together from localhost, download the pinned browser export once with the Hugging Face CLI or uv installed.

```sh
pnpm install --frozen-lockfile
pnpm model:download
pnpm dev
```

Open the localhost URL printed by Vite. If `static/models/haru-4b` already contains a prepared export, you can skip the model download.

To reproduce the conversion from the original checkpoint, run `bash scripts/prepare-model.sh`. This uses Bash, curl, tar, and uv. It downloads and verifies the pinned 10.54 GB checkpoint and writes the browser graphs into `static/models/haru-4b`. Allow about 30 GB of free disk space for conversion. Set `HARU_CHECKPOINT_DIR` to reuse an existing checkpoint.

## Deploy to GitHub Pages

The Pages workflow publishes each push to `main`. A fork can use the same workflow after enabling **Settings → Pages → Build and deployment → Source → GitHub Actions**. The workflow reads the site's project path from GitHub and packages the static app. The original model revision is pinned in [scripts/model-source.sh](scripts/model-source.sh). The worker pins its compressed download revision separately so browsers can reuse the original cache. [Transport catalog](src/lib/haru/packed-model.ts)

Run `pnpm build:pages` to produce the Pages artifact in `build-pages/`. For a custom project path, set `HARU_PAGES_BASE=/your-repository` when building. The development server and the ordinary `pnpm build` continue to use locally prepared model files.

## Use the studio

- **Settings → Character** selects one of the nine supported languages and edits the character card, acknowledgments, relationship, situation, and who speaks first.
- **Settings → Voice** records or uploads a reference and adjusts voice guidance. Use a clean clip of one speaker, 3 seconds to 3 minutes, with permission to use their voice. Shorter clips take less time to prepare.
- **Settings → Generation** exposes temperature, top-k, top-p, speech onset bias, seed, session frame limit, and DRY repetition controls.
- **Haru’s transcript** shows timestamped phrases in a fixed-height, scrolling list. Timestamps mark the first model frame of each phrase. Scroll back to read a passage, select **Latest** to resume following, or open **View all** to browse and export the full timestamped transcript. The model transcribes its side of the conversation. Settings persist in the browser. Voice clips and the current transcript are held in memory.

## Explore the model

Select **Play example** to hear and inspect a 16-second recording before downloading any weights. The conversation score puts Haru’s voice, the microphone, and the final hidden state on one timeline. The two audio envelopes share a linear amplitude scale. Each uses 200-sample RMS windows, or 8.33 ms at 24 kHz. The **State change** lane measures how far the final hidden activation profile moved between consecutive 400 ms samples. Each profile contains the RMS activation of 64 groups of 40 adjacent features. The percentage is 100 times the Euclidean distance between profiles divided by the length of the earlier profile. A missing sample breaks the comparison. Select a peak to inspect its time, which audio channels were audible, and the group with the largest change. When text was generated near that sample, the inspector also shows the phrase and its own onset time.

Click a phrase to seek to its onset. Scrub the ruler to hear or inspect a different moment, or pin a point for its time and measured value. The score uses Canvas 2D. Moving the playhead updates the overlay and reuses the chart bitmap. Inference runs on WebGPU. Live microphone audio, generated speech, and model telemetry stay on the device.

A complete **998 MB** mixed one-bit/two-bit checkpoint ran in hardware Chromium. It produced incoherent text and severely clipped audio on a fixed voice replay. The compression experiments include its packer, a tested four-bit speech codec, and the results of separately quantizing the speech head. [Compression measurements](experiments/haru-compression.md) · [998 MB replay and reproduction](experiments/one-gb-prototype.md) · [Teacher targets for distillation](experiments/distillation-pilot.md)

## Runtime

The five ONNX graphs contain the Haru language backbone, token and speech projections, causal microphone encoder, guided MeanFlow head, and speech decoder. The language model uses 8-bit weights. The audio networks use half-precision weights with higher-precision arithmetic where the checkpoint needs its range. A worker runs the model and retains its recurrent state between frames. An AudioWorklet captures 3,200-sample frames at 24 kHz. The player measures frame arrivals and schedules audio ahead on the Web Audio clock. It builds a reserve during quiet sections. If that reserve runs low during a word, the player can extend a short matching section of the waveform at its original pitch. A late voiced block resumes with a 15 ms scheduling guard. The score shows the original model frames and their unmodified amplitudes. **Session details** shows the buffer depth, playback gaps and inference time against the 133 ms deadline. The local build serves all assets from the same origin. The Pages build serves the app, fonts and runtime from GitHub Pages and fetches the model from its pinned Hugging Face export.

On a 32 GB Apple M4 in Chromium the original player left 18 gaps longer than 5 ms inside speech during a 140-frame production run. A later buffer-only player removed those small gaps but inserted two mid-word pauses totaling 1.16 s in a 180-frame run deliberately paced at 155 ms per 133 ms block. Replaying the exact audio and arrival times through the current player yielded zero voiced gaps. Its median scheduling lead was 404 ms. It extended 29 of the 180 blocks, adding 515 ms across the complete recording. A live repeat at the same 155 ms cadence also had zero voiced gaps and a 389 ms median scheduling lead. On faster passages the original PCM goes straight to the speaker. Sustained GPU slowdowns can still outrun this limited correction.

Ending a live conversation releases the microphone and resets conversation state. The worker can keep the loaded models for up to 60 seconds in a visible tab, so starting another conversation can reuse the weights. In a fixed-input 120-frame test on the M4, model preparation and the first output took 11.90 s on the first call and 0.43 s on an immediate restart. Both calls emitted identical tokens and 384,000 FP32 PCM samples. Under a controlled 145 ms processing cadence with recorded questions and pauses, trimming queued digital silence reduced the median wait for voiced microphone input from 1.56 s to 0.53 s. These figures measure model startup and input backlog separately.

The worker prepares the microphone encoder and one-token decoding kernels before listening begins. In a separate 155-frame fixed-input test, the optimized worker generated identical tokens and PCM, including speech resumed after digital silence.

The original model is a pretrained spoken dialogue model. Its response time depends on the device, and the character and voice reference influence how it sounds. [Haru-4B model card](https://huggingface.co/higurashi-ai/Haru-4B) · [Upstream implementation](https://github.com/higurashi-ai/Haru)

## Build and verify

```sh
pnpm check
pnpm lint
pnpm exec vitest run
pnpm exec playwright test
pnpm build
pnpm preview
```

The static build in `build/` includes the prepared model and can be served on localhost or HTTPS. The build process makes copies of the model assets, so leave extra disk space when building.

To exercise the production UI, model, microphone capture, and playback together, run the hardware smoke test against the preview URL. It uses Chromium’s test microphone, blocks external HTTP requests, and checks three frames of locally generated PCM. It requires Node 22.18+ and a hardware WebGPU adapter.

```sh
pnpm exec playwright install chromium
node scripts/verify-session.ts http://localhost:4173
```

For a sustained playback check, add `--frames=140` and optionally `--mic=/absolute/path/to/mono-48khz.wav`. The report counts gaps over 5 ms between adjacent audible blocks and reports warm frame-arrival intervals.

To verify the live deployment, run `node scripts/verify-session.ts https://neovand.github.io/haru-voice-studio/ --hosted`. This downloads the model into a temporary browser profile, checks generated speech and timestamped text, then reloads and runs a second session with weight downloads blocked. Add `--compact` for a fresh 4-bit download, or `--compare-codec` to switch to the experimental speech codec, reload it from cache, and switch back to the original. Add `--restart` to also measure a new conversation started immediately in the same tab. The report includes the time from starting a session to its first generated audio frame.

Model, font, and third-party license details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
