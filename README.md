# Haru Voice Studio

[Open Haru](https://neovand.github.io/haru-voice-studio/) and select **Start session**. The first session downloads about **7.1 GB** from Hugging Face when browser storage is available. The browser caches the model and shares its vocabulary table across two model graphs. Browsers without persistent storage can stream the full 7.8 GB export. Clearing site data or using a private window can require another download. [Browser model files](https://huggingface.co/mohsenvand/Haru-4B-ONNX/tree/bcd91dc1834d42f16ae454723e84baf6004c8deb)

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

The Pages workflow publishes each push to `main`. A fork can use the same workflow after enabling **Settings → Pages → Build and deployment → Source → GitHub Actions**. The workflow reads the site's project path from GitHub and packages the static app. Model downloads use the immutable Hugging Face revision in [scripts/model-source.sh](scripts/model-source.sh).

Run `pnpm build:pages` to produce the Pages artifact in `build-pages/`. For a custom project path, set `HARU_PAGES_BASE=/your-repository` when building. The development server and the ordinary `pnpm build` continue to use locally prepared model files.

## Use the studio

- **Settings → Character** selects one of the nine supported languages and edits the character card, acknowledgments, relationship, situation, and who speaks first.
- **Settings → Voice** records or uploads a reference and adjusts voice guidance. Use a clean clip of one speaker, 3 seconds to 3 minutes, with permission to use their voice. Shorter clips take less time to prepare.
- **Settings → Generation** exposes temperature, top-k, top-p, speech onset bias, seed, session frame limit, and DRY repetition controls.
- **Transcript** displays and downloads Haru’s generated words. The model’s text stream covers its side of the conversation. Settings persist in the browser. Voice clips and the current transcript are held in memory.

## Explore the model

Select **Play example reply** to hear a 16-second recording from the browser model and explore its activation field before downloading any weights. The champagne **Voice** filaments, seafoam **Microphone** filaments and violet **Hidden state** filaments follow the same conversation clock. Select a label to focus its measurements while all three stay in view. Scrub the waveform, click a phrase in the transcript, or inspect a point in the field to locate a frame and channel. A custom WebGPU shader draws the measured signals as a translucent field of fine filaments. As the recording plays, the current frame lights up on the surface. Canvas 2D draws the field when GPU rendering is unavailable. The example uses a synthetic English question and reference voice.

During a call the field shows your session's incoming and outgoing acoustic latents, with 64 channels per 133 ms frame. The final language-model hidden vector has 2,560 values. The worker samples it every third frame and displays the RMS of 40 adjacent values in each of 64 groups. Live microphone audio and live traces stay local.

The [compression experiments](experiments/haru-compression.md) include a real ternary MLP export, a codec-only Q4 simulation with paired speech samples, a lossless transfer benchmark, and a size budget for a distilled model below 1 GB.

## Runtime

The five ONNX graphs contain the Haru language backbone, token and speech projections, causal microphone encoder, guided MeanFlow head, and speech decoder. The language model uses 8-bit weights. The audio networks use half-precision weights with higher-precision arithmetic where the checkpoint needs its range. A worker runs the model and retains its recurrent state between frames. An AudioWorklet captures 3,200-sample frames at 24 kHz. The local build serves all assets from the same origin. The Pages build serves the app, fonts and runtime from GitHub Pages and fetches the model from its pinned Hugging Face export.

On a 32 GB Apple M4 in Chromium, the warmed worker processed a frame in a median of 122 ms across a 25-frame test. The audio deadline is 133 ms. A separate 120-frame session answered a microphone question, and independent local transcription confirmed the spoken response.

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

To verify the live deployment, run `node scripts/verify-session.ts https://neovand.github.io/haru-voice-studio/ --hosted`. This downloads the model into a temporary browser profile, checks generated speech and text, then reloads and runs a second session with weight downloads blocked.

Model, font, and third-party license details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
