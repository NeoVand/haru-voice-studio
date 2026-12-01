// From the project root, run with Node 24+ and Playwright Chromium installed:
// node scripts/compare_models.ts --input question.wav --reference voice.wav --out /tmp/haru-ab \
//   --model A=static/models/haru-4b --model B=/path/to/experimental/haru-4b
// Add --trace to write the worker’s latent, token and timing telemetry to NAME.trace.json.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { createServer as createHttpServer } from 'node:http';
import { once } from 'node:events';
import type { AddressInfo } from 'node:net';
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import type { HaruEngine as HaruEngineType } from '../src/lib/haru/engine';
import type { HaruTrace } from '../src/lib/haru/trace';
import type { defaultSettings } from '../src/lib/haru/settings';

const { values } = parseArgs({
	options: {
		input: { type: 'string' },
		reference: { type: 'string' },
		out: { type: 'string' },
		model: { type: 'string', multiple: true },
		frames: { type: 'string', default: '120' },
		seed: { type: 'string', default: '123' },
		trace: { type: 'boolean', default: false }
	}
});
assert.ok(values.input && values.reference && values.out && values.model?.length,
	'Provide --input question.wav --reference voice.wav --out DIR and one or more --model NAME=DIR.');
const frames = Number(values.frames);
const seed = Number(values.seed);
assert.ok(Number.isInteger(frames) && frames >= 12 && frames <= 27000, 'Use 12–27,000 frames.');
assert.ok(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff, 'Use an unsigned 32-bit seed.');
const models = values.model.map((spec) => {
	const split = spec.indexOf('=');
	const name = spec.slice(0, split);
	assert.ok(split > 0 && /^[\w-]+$/.test(name) && spec.slice(split + 1), 'Use --model NAME=DIR.');
	return { name, dir: resolve(spec.slice(split + 1)) };
});
assert.equal(new Set(models.map((model) => model.name)).size, models.length, 'Model names must be unique.');
const out = resolve(values.out);
await mkdir(out, { recursive: true });
const [input, reference] = await Promise.all([readFile(values.input), readFile(values.reference)]);
const digest = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
const persona = 'Haru is a friendly English speaker. She speaks simply, warmly, and clearly.';
const warmupSteps = 10;
let modelDir = '';
const served = new Set<string>();
const vite = await createServer({
	server: { middlewareMode: true, hmr: false, watch: null },
	define: { 'import.meta.env.VITE_HARU_MODEL_BASE_URL': '""' }
});
// Serve the selected directory before Vite or SvelteKit can serve the default static weights.
const http = createHttpServer((req, res) => {
	const { pathname } = new URL(req.url || '/', 'http://localhost');
	const prefix = '/models/haru-4b/';
	if (!pathname.startsWith(prefix)) return vite.middlewares(req, res);
	const relative = pathname.slice(prefix.length);
	if (!/^(onnx\/)?[\w.-]+$/.test(relative) || relative.includes('..')) {
		res.writeHead(404).end();
		return;
	}
	const file = join(modelDir, relative);
	void stat(file).then((info) => {
		res.writeHead(200, {
			'content-length': info.size, 'cache-control': 'no-store',
			'content-type': relative.endsWith('.json') ? 'application/json' : 'application/octet-stream'
		});
		if (req.method === 'HEAD') return res.end();
		served.add(relative);
		const stream = createReadStream(file);
		stream.on('error', (err) => res.destroy(err));
		res.on('close', () => stream.destroy());
		stream.pipe(res);
	}).catch(() => res.writeHead(404).end());
});
try {
	http.listen(0, '127.0.0.1');
	await once(http, 'listening');
	const origin = 'http://127.0.0.1:' + (http.address() as AddressInfo).port;
	for (const model of models) {
		modelDir = model.dir;
		const backbone = 'onnx/backbone.onnx';
		const graph = await readFile(join(modelDir, backbone));
		const graphHash = digest(graph);
		const servedGraph = await fetch(origin + '/models/haru-4b/' + backbone);
		assert.equal(servedGraph.status, 200);
		assert.equal(digest(Buffer.from(await servedGraph.arrayBuffer())), graphHash, 'Wrong backbone was served.');
		served.clear();
		console.error('Evaluating', model.name, model.dir);
		const browser = await chromium.launch({ args: [
			'--enable-gpu', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
			...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])
		] });
		try {
			const page = await browser.newPage();
			page.on('console', (message) => {
				if (message.text().startsWith('[haru-eval]')) console.error(message.text());
			});
			await page.goto(origin);
			const result = await page.evaluate(async (args) => {
				const gpu = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
				if (!gpu || gpu.info.isFallbackAdapter || !gpu.features.has('shader-f16'))
					throw new Error('Hardware WebGPU with shader-f16 is required.');
				async function decode(encoded: string) {
					const data = Uint8Array.from(atob(encoded), (x) => x.charCodeAt(0));
					const context = new OfflineAudioContext(1, 1, 24000);
					const clip = await context.decodeAudioData(data.buffer);
					if (clip.numberOfChannels !== 1) throw new Error('Supply mono audio.');
					return clip.getChannelData(0);
				}
				const [question, voice] = await Promise.all([decode(args.input), decode(args.reference)]);
				if (voice.length < 72000 || voice.length > 180 * 24000) throw new Error('Use a 3–180 second reference.');
				const engineModule = '/src/lib/haru/engine.ts';
				const settingsModule = '/src/lib/haru/settings.ts';
				const { HaruEngine } = await import(engineModule) as { HaruEngine: typeof HaruEngineType };
				const { defaultSettings } = await import(settingsModule) as { defaultSettings: SettingsFactory };
				let lastStatus = '';
				const engine = new HaruEngine((status) => {
					if (status !== lastStatus) console.info('[haru-eval]', status);
					lastStatus = status;
				});
				try {
					const settings = { ...defaultSettings(), seed: args.seed, maxFrames: args.frames, persona: args.persona };
					let frame = await engine.start(settings, voice);
					let transcript = '';
					let pcm = '';
					const stepsMs: number[] = [];
					const trace: HaruTrace[] = [];
					for (let n = 0; n < args.frames; n++) {
						if (n) {
							const input = new Float32Array(3200);
							input.set(question.subarray((n - 1) * 3200, n * 3200));
							const start = performance.now();
							frame = await engine.step(input);
							stepsMs.push(performance.now() - start);
						}
						if (frame.audio.length !== 3200 || !frame.audio.every(Number.isFinite)) throw new Error('Invalid output PCM.');
						const bytes = new Uint8Array(6400);
						const view = new DataView(bytes.buffer);
						frame.audio.forEach((value, i) => view.setInt16(i * 2, Math.round(value * 32767), true));
						pcm += String.fromCharCode(...bytes);
						transcript += frame.text;
						if (args.trace) {
							if (!frame.trace) throw new Error('The worker did not return frame telemetry.');
							trace.push(frame.trace);
						}
					}
					const warm = stepsMs.slice(args.warmupSteps).sort((a, b) => a - b);
					const percentile = (p: number) => warm[Math.ceil(warm.length * p) - 1];
					return {
						pcm: btoa(pcm), trace, gpu: gpu.info.vendor + ' ' + gpu.info.architecture, settings,
						transcript: transcript.trim(), p50Ms: percentile(0.50), p95Ms: percentile(0.95),
						warmSteps: warm.length, overFrameBudget: warm.filter((ms) => ms > 1000 / 7.5).length,
						stepsMs, inputSamples: question.length, referenceSamples: voice.length
					};
				} finally { engine.dispose(); }
			}, { input: input.toString('base64'), reference: reference.toString('base64'), seed, frames, persona, warmupSteps, trace: values.trace });
			assert.ok(served.has(backbone) && served.has('onnx/backbone.onnx_data'), 'The worker did not read the selected model.');
			const { pcm, trace, ...metrics } = result;
			if (values.trace) await writeFile(join(out, model.name + '.trace.json'), JSON.stringify(trace) + '\n');
			const audio = Buffer.from(pcm, 'base64');
			let peak = 0, sumSquares = 0;
			for (let i = 0; i < audio.length; i += 2) {
				const sample = audio.readInt16LE(i) / 32768;
				peak = Math.max(peak, Math.abs(sample));
				sumSquares += sample * sample;
			}
			const rms = Math.sqrt(sumSquares / (audio.length / 2));
			const wav = Buffer.alloc(44);
			wav.write('RIFF');
			wav.writeUInt32LE(36 + audio.length, 4);
			wav.write('WAVEfmt ', 8);
			wav.writeUInt32LE(16, 16);
			wav.writeUInt16LE(1, 20);
			wav.writeUInt16LE(1, 22);
			wav.writeUInt32LE(24000, 24);
			wav.writeUInt32LE(48000, 28);
			wav.writeUInt16LE(2, 32);
			wav.writeUInt16LE(16, 34);
			wav.write('data', 36);
			wav.writeUInt32LE(audio.length, 40);
			await writeFile(join(out, model.name + '.wav'), Buffer.concat([wav, audio]));
			await writeFile(join(out, model.name + '.json'), JSON.stringify({
				model, graphSha256: graphHash, servedFiles: [...served].sort(), browser: browser.version(), inputSha256: digest(input), referenceSha256: digest(reference),
				frames, warmupSteps, peak, rms, ...metrics
			}, null, 2) + '\n');
			console.log(JSON.stringify({ model: model.name, p50Ms: metrics.p50Ms, p95Ms: metrics.p95Ms, transcript: metrics.transcript, out }));
		} finally { await browser.close(); }
	}
} finally {
	http.closeAllConnections();
	http.close();
	await vite.close();
}

type SettingsFactory = typeof defaultSettings;
