// Run after preparing the browser weights. Pass a dev or preview URL to
// exercise an existing server. Otherwise start the project on a free port.
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { chromium, type BrowserContext } from 'playwright';
import { createServer } from 'vite';

interface PlayedFrame { samples: number; finite: boolean; peak: number }
declare global {
	interface Window { haruPlayback: PlayedFrame[] }
}

const appUrl = process.argv.at(2);
const hosted = process.argv.includes('--hosted');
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
			'--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'
		]
	});
	const page = await context.newPage();
	page.on('pageerror', (error) => console.error(error.message));
	page.on('console', (message) => {
		if (message.type() === 'error') console.error(message.text());
	});
	let checkCachedWeights = false;
	const externalRequests: string[] = [];
	const fetchedWeights = new Set<string>();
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
		if (hosted && ['GET', 'HEAD', 'OPTIONS'].includes(request.method()) && (mirror || cdn) && !(weight && checkCachedWeights)) {
			if (weight) fetchedWeights.add(target.pathname);
			return route.continue();
		}
		externalRequests.push(request.method() + ' ' + target.origin + target.pathname);
		await route.abort();
	});
	await page.addInitScript(() => {
		window.haruPlayback = [];
		// Forward calls with their original node as the receiver below.
		// eslint-disable-next-line @typescript-eslint/unbound-method
		const start = AudioBufferSourceNode.prototype.start;
		AudioBufferSourceNode.prototype.start = function (...args) {
			const buffer = this.buffer;
			if (buffer?.sampleRate === 24000 && buffer.length === 3200) {
				const samples = buffer.getChannelData(0);
				window.haruPlayback.push({
					samples: samples.length,
					finite: samples.every(Number.isFinite),
					peak: samples.reduce((peak, value) => Math.max(peak, Math.abs(value)), 0)
				});
			}
			return start.apply(this, args);
		};
	});
	await page.goto(url, { waitUntil: 'networkidle' });
	const adapter = await page.evaluate(async () => {
		const gpu = await navigator.gpu?.requestAdapter();
		return gpu && { vendor: gpu.info.vendor, hardware: !gpu.info.isFallbackAdapter, fp16: gpu.features.has('shader-f16') };
	});
	assert.ok(adapter?.hardware && adapter.fp16, 'A hardware WebGPU adapter with shader-f16 is required.');

	await page.getByRole('button', { name: 'Settings', exact: true }).click();
	const dialog = page.getByRole('dialog');
	await dialog.getByRole('checkbox', { name: /speak first/i }).check();
	await dialog.getByRole('button', { name: 'Generation' }).click();
	await dialog.getByLabel('Session frame limit').fill('3');
	await dialog.getByLabel('Random seed').fill('123');
	await dialog.getByRole('button', { name: 'Save settings' }).click();
	for (const cached of hosted ? [false, true] : [false]) {
		checkCachedWeights = cached;
		if (cached) await page.reload({ waitUntil: 'networkidle' });
		await page.getByRole('button', { name: 'Start session' }).click();
		await page.waitForFunction(
			() => window.haruPlayback.length >= 3 || document.querySelector('[role="alert"]')?.textContent?.trim(),
			undefined, { timeout: hosted ? 1_200_000 : 300_000 }
		);
		const errors = await page.getByRole('alert').allTextContents();
		if (errors.length) throw new Error(errors.join(' '));
		await page.getByRole('button', { name: 'Start session' }).waitFor({ timeout: 5_000 });
		const frames = await page.evaluate(() => window.haruPlayback);
		assert.equal(frames.length, 3, 'The configured frame limit was not applied.');
		assert.ok(frames.every((frame) => frame.finite), 'PCM contains non-finite values');
		assert.ok(frames.some((frame) => frame.peak > 0), 'The generated audio is entirely zero');
		assert.deepEqual(externalRequests, [], 'Unexpected network requests');
		await page.getByRole('slider', { name: 'Session trace position' }).waitFor();
		// By the third live frame the worker has supplied both acoustic streams and a hidden-state sample.
		await page.waitForFunction(() => {
			const streams = document.querySelector('canvas[data-streams]')?.getAttribute('data-streams');
			return ['inputLatent', 'outputLatent', 'hidden'].every((name) => streams?.includes(name));
		});
		await page.getByRole('button', { name: 'Transcript', exact: true }).click();
		const transcript = await page.getByRole('dialog').locator('.reading').innerText();
		assert.ok(transcript.trim(), 'Haru did not emit any speech text.');
		console.log(JSON.stringify({ gpu: adapter.vendor, frames, transcript, cached: checkCachedWeights }, null, 2));
	}
	if (hosted) {
		assert.equal(fetchedWeights.size, 14, 'Expected fourteen distinct weight downloads with a shared vocabulary table.');
		assert.ok(![...fetchedWeights].some((path) => path.endsWith('/embed.onnx_data')), 'The tied vocabulary table was fetched twice.');
	}
} finally {
	await context?.close();
	await rm(profile, { recursive: true, force: true });
	await server?.close();
}
