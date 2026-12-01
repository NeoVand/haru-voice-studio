// Run after preparing the browser weights. Pass a dev or preview URL to
// exercise an existing server. Otherwise start the project on a free port.
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium, type BrowserContext } from 'playwright';
import { createServer } from 'vite';
import transport from '../src/lib/haru/packed-model.json' with { type: 'json' };

interface PlayedFrame {
	samples: number;
	finite: boolean;
	peak: number;
	rms: number;
	duration: number;
	scheduled: number;
	received: number;
	pageTime: number;
}
declare global {
	interface Window { haruPlayback: PlayedFrame[] }
}

function capturePlayback() {
	window.haruPlayback = [];
	// Forward calls with their original node as the receiver below.
	// eslint-disable-next-line @typescript-eslint/unbound-method
	const start = AudioBufferSourceNode.prototype.start;
	AudioBufferSourceNode.prototype.start = function (...args) {
		const buffer = this.buffer;
		if (buffer?.sampleRate === 24000 && buffer.length >= 3200 && buffer.length <= 3840) {
			const samples = buffer.getChannelData(0);
			const received = this.context.currentTime;
			window.haruPlayback.push({
				samples: samples.length,
				duration: buffer.duration,
				scheduled: Math.max(args[0] ?? received, received),
				received,
				pageTime: performance.now(),
				rms: Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length),
				finite: samples.every(Number.isFinite),
				peak: samples.reduce((peak, value) => Math.max(peak, Math.abs(value)), 0)
			});
		}
		return start.apply(this, args);
	};
}

function measurePlayback(frames: PlayedFrame[]) {
	const gaps = [];
	const arrivalIntervals: number[] = [];
	let voicedGapsOver5Ms = 0;
	let voicedGapSeconds = 0;
	let nativeFrames = 0;
	let minSamples = Infinity;
	let maxSamples = 0;
	let audioSeconds = 0;
	const ms = (seconds: number) => Math.round(seconds * 100_000) / 100;

	for (let i = 0; i < frames.length; i++) {
		const current = frames[i];
		if (current.samples === 3200) nativeFrames++;
		minSamples = Math.min(minSamples, current.samples);
		maxSamples = Math.max(maxSamples, current.samples);
		audioSeconds += current.duration;
		if (i === 0) continue;

		const previous = frames[i - 1];
		const previousEnd = previous.scheduled + previous.duration;
		const arrivalInterval = current.received - previous.received;
		if (i > 10) arrivalIntervals.push(1000 * arrivalInterval);
		const gap = current.scheduled - previousEnd;
		if (gap <= 0.005 + 1e-9) continue;

		const voiced = Math.min(previous.rms, current.rms) > 0.002;
		if (voiced) {
			voicedGapsOver5Ms++;
			voicedGapSeconds += gap;
		}
		// The signed remaining time distinguishes late PCM from a deliberate scheduling pause.
		gaps.push({
			frame: i + 1,
			gapMs: ms(gap),
			voiced,
			previousRms: Number(previous.rms.toPrecision(6)),
			currentRms: Number(current.rms.toPrecision(6)),
			receivedIntervalMs: ms(arrivalInterval),
			previousLeadMs: ms(previous.scheduled - previous.received),
			leadMs: ms(current.scheduled - current.received),
			remainingAtArrivalMs: ms(previousEnd - current.received),
			previousSamples: previous.samples,
			samples: current.samples,
			previousDurationMs: ms(previous.duration),
			durationMs: ms(current.duration)
		});
	}
	arrivalIntervals.sort((a, b) => a - b);
	return {
		nativeFrames,
		expandedFrames: frames.length - nativeFrames,
		minSamples: frames.length ? minSamples : 0,
		maxSamples,
		audioDurationMs: ms(audioSeconds),
		voicedGapsOver5Ms,
		voicedGapMs: Math.round(1000 * voicedGapSeconds),
		warmArrivalP50Ms: arrivalIntervals[Math.floor(arrivalIntervals.length * 0.5)],
		warmArrivalP95Ms: arrivalIntervals[Math.floor(arrivalIntervals.length * 0.95)],
		gapsOver5Ms: gaps
	};
}

const args = process.argv.slice(2);
const appUrl = args.find((value) => !value.startsWith('--'));
const frameLimit = Number(args.find((value) => value.startsWith('--frames='))?.slice(9) ?? 3);
assert.ok(Number.isInteger(frameLimit) && frameLimit >= 3 && frameLimit <= 27000, 'Use --frames=3 to --frames=27000.');
const micFile = args.find((value) => value.startsWith('--mic='))?.slice(6);
const hosted = process.argv.includes('--hosted');
const compareCodec = hosted && args.includes('--compare-codec');
const compact = args.includes('--compact');
assert.ok(!compact || (hosted && !compareCodec), 'Use --compact with --hosted to time a fresh 4-bit codec installation.');
const server = appUrl ? null : await createServer({
	server: { host: '127.0.0.1', port: 0, hmr: false, watch: null }
});
const profile = await mkdtemp(join(tmpdir(), 'haru-gpu-check-'));
let context: BrowserContext | undefined;
try {
	await server?.listen();
	const url = appUrl ?? server?.resolvedUrls?.local[0];
	assert.ok(url, 'The local web server did not start.');
	const origin = new URL(url).origin;
	context = await chromium.launchPersistentContext(profile, {
		permissions: ['microphone'],
		args: [
			'--enable-gpu', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
			...(process.platform === 'darwin' ? ['--use-angle=metal'] : []),
			'--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
			...(micFile ? ['--use-file-for-fake-audio-capture=' + micFile] : [])
		]
	});
	const page = await context.newPage();
	page.on('pageerror', (error) => console.error(error.message));
	page.on('console', (message) => {
		if (message.type() === 'error') console.error(message.text());
	});
	let checkCachedWeights = false;
	let codecSwitch = false;
	const codecRequests = new Set<string>();
	const externalRequests: string[] = [];
	const fetchedWeights = new Set<string>();
	const packedRequests = new Set<string>();
	await context.route('**/*', async (route) => {
		const request = route.request();
		const target = new URL(request.url());
		if (!['http:', 'https:'].includes(target.protocol) || target.origin === origin) {
			return route.continue();
		}
		const mirror = target.origin === 'https://huggingface.co'
			&& /^\/mohsenvand\/Haru-4B-ONNX\/resolve\/[0-9a-f]{40}\//.test(target.pathname);
		const cdn = target.protocol === 'https:' && target.hostname.endsWith('.hf.co');
		const weight = mirror && target.pathname.includes('.onnx_data');
		if (codecSwitch && weight && !target.pathname.endsWith('.hcq4')) {
			externalRequests.push('Unexpected weight on codec switch ' + target.pathname);
			return route.abort();
		}
		if (hosted && ['GET', 'HEAD', 'OPTIONS'].includes(request.method()) && (mirror || cdn) && !(weight && checkCachedWeights)) {
			if (mirror && target.pathname.endsWith('.hcq4')) codecRequests.add(target.pathname.split('/').at(-1)!);
			else if (weight) fetchedWeights.add(target.pathname);
			if (mirror && target.pathname.endsWith('.hgz')) packedRequests.add(target.pathname.split('/').slice(5).join('/'));
			return route.continue();
		}
		externalRequests.push(request.method() + ' ' + target.origin + target.pathname);
		await route.abort();
	});
	await page.addInitScript(capturePlayback);
	await page.goto(url, { waitUntil: 'networkidle' });
	const adapter = await page.evaluate(async () => {
		const gpu = await navigator.gpu?.requestAdapter();
		return gpu && { vendor: gpu.info.vendor, hardware: !gpu.info.isFallbackAdapter, fp16: gpu.features.has('shader-f16') };
	});
	assert.ok(adapter?.hardware && adapter.fp16, 'A hardware WebGPU adapter with shader-f16 is required.');

	await page.getByRole('button', { name: 'Settings', exact: true }).click();
	const dialog = page.getByRole('dialog');
	await dialog.getByRole('checkbox', { name: /speak first/i }).check();
	if (compact) {
		await dialog.getByRole('button', { name: 'Voice', exact: true }).click();
		await dialog.getByRole('checkbox', { name: /4-bit speech codec/i }).check();
	}
	await dialog.getByRole('button', { name: 'Generation' }).click();
	await dialog.getByLabel('Session frame limit').fill(String(frameLimit));
	await dialog.getByLabel('Random seed').fill('123');
	await dialog.getByRole('button', { name: 'Save settings' }).click();
	const sessions = ['fresh'];
	if (args.includes('--restart')) sessions.push('warm');
	if (hosted) sessions.push('cached');
	if (compareCodec) sessions.push('compact', 'compact-cached', 'original-again');
	for (const mode of sessions) {
		codecSwitch = mode === 'compact';
		checkCachedWeights = mode !== 'fresh' && !codecSwitch;
		if (mode === 'compact' || mode === 'original-again') {
			await page.getByRole('button', { name: 'Settings', exact: true }).click();
			await dialog.getByRole('button', { name: 'Voice', exact: true }).click();
			await dialog.getByRole('checkbox', { name: /4-bit speech codec/i }).setChecked(codecSwitch);
			await dialog.getByRole('button', { name: 'Save settings' }).click();
		}
		if (mode === 'cached' || mode === 'compact-cached') await page.reload({ waitUntil: 'networkidle' });
		const started = await page.evaluate(() => {
			window.haruPlayback = [];
			return performance.now();
		});
		await page.getByRole('button', { name: 'Start session' }).click();
		await page.waitForFunction(
			(limit) => window.haruPlayback.length >= limit || document.querySelector('[role="alert"]')?.textContent?.trim(),
			frameLimit, { timeout: Math.max(hosted ? 1_200_000 : 300_000, frameLimit * 1_000) }
		);
		const errors = await page.getByRole('alert').allTextContents();
		if (errors.length) throw new Error(errors.join(' '));
		await page.getByRole('button', { name: 'Start session' }).waitFor({ timeout: 5_000 });
		const frames = await page.evaluate(() => window.haruPlayback);
		assert.equal(frames.length, frameLimit, 'The configured frame limit was not applied.');
		assert.ok(frames.every((frame) => frame.finite), 'PCM contains non-finite values');
		assert.ok(frames.some((frame) => frame.peak > 0), 'The generated audio is entirely zero');
		assert.deepEqual(externalRequests, [], 'Unexpected network requests');
		await page.getByRole('slider', { name: 'Session trace position' }).waitFor();
		// A state change needs two measured hidden profiles (frames 1 and 4).
		await page.waitForFunction((limit) => {
			const streams = document.querySelector('canvas[data-streams]')?.getAttribute('data-streams');
			const required = limit < 4 ? ['inputRms', 'outputRms'] : ['inputRms', 'outputRms', 'hidden'];
			return required.every((name) => streams?.includes(name));
		}, frameLimit);
		await page.getByRole('button', { name: 'Transcript', exact: true }).click();
		const reading = page.getByRole('dialog').locator('.reading');
		await reading.locator('time').first().waitFor();
		const transcript = await reading.innerText();
		assert.match(transcript, /\d+:\d{2}/, 'Haru did not timestamp its speech.');
		console.log(JSON.stringify({
			gpu: adapter.vendor,
			frames: frameLimit,
			transcript,
			mode,
			compactCodec: compact || mode === 'compact' || mode === 'compact-cached',
			startToFirstFrameMs: Math.round(frames[0].pageTime - started),
			cached: checkCachedWeights,
			...measurePlayback(frames)
		}, null, 2));
		await page.getByRole('button', { name: 'Close transcript' }).click();
	}
	if (compareCodec || compact) {
		assert.deepEqual(codecRequests, new Set(['encoder.onnx_data.hcq4', 'decoder.onnx_data.hcq4']));
	}
	if (hosted) {
		assert.equal(fetchedWeights.size, compact ? 12 : 14, 'Unexpected number of original weight shards.');
		const expected = Object.entries(transport.files)
			.filter(([name]) => !compact || !['onnx/encoder.onnx_data', 'onnx/decoder.onnx_data'].includes(name))
			.map(([, file]) => file.file);
		assert.deepEqual(packedRequests, new Set(expected),
			'The public app should fetch the complete packed transport.');
		assert.ok(![...fetchedWeights].some((path) => path.includes('/embed.onnx_data.hgz')), 'The tied vocabulary table was fetched twice.');
	}
} finally {
	await context?.close();
	await rm(profile, { recursive: true, force: true });
	await server?.close();
}
