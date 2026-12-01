// Run from the project root with the local browser export already prepared.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { link, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import type { TeacherStep } from './teacher-worker';
import type { EngineReply, EngineRequest, HaruFrame } from '../src/lib/haru/engine';
import type { defaultSettings } from '../src/lib/haru/settings';

const { values } = parseArgs({ options: {
	input: { type: 'string' }, reference: { type: 'string' }, out: { type: 'string' },
	frames: { type: 'string', default: '120' }, seed: { type: 'string', default: '123' }
} });
assert.ok(values.input && values.reference && values.out, 'Use --input mono.wav --reference voice.wav --out session.json');
const frames = Number(values.frames), seed = Number(values.seed);
assert.ok(Number.isInteger(frames) && frames >= 2 && frames <= 1000, 'Choose 2–1,000 frames per export.');
assert.ok(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff);
async function fingerprint(path: string) {
	const hash = createHash('sha256');
	for await (const chunk of createReadStream(path)) hash.update(chunk as Buffer);
	return hash.digest('hex');
}
const root = 'static/models/haru-4b/';
const manifest = JSON.parse(await readFile('src/lib/haru/model-files.json', 'utf8')) as Record<string, number>;
const modelFiles: Record<string, string> = {};
for (const name of Object.keys(manifest)) modelFiles[name] = await fingerprint(root + name);
const [input, reference] = await Promise.all([readFile(values.input), readFile(values.reference)]);
const server = await createServer({
	define: { 'import.meta.env.VITE_HARU_MODEL_BASE_URL': '""' },
	server: { port: 0, host: '127.0.0.1', hmr: false, watch: null,
		fs: { allow: [join(process.cwd(), 'scripts/teacher-worker.ts')] } }
});
try {
	await server.listen();
	const browser = await chromium.launch({ args: [
		'--enable-gpu', '--enable-unsafe-webgpu', '--ignore-gpu-blocklist',
		...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])
	] });
	try {
		const page = await browser.newPage();
		page.on('console', (msg) => { if (msg.text().startsWith('[teacher]')) console.error(msg.text()); });
		await page.goto(server.resolvedUrls!.local[0]);
		const result = await page.evaluate(async (args) => {
			const gpu = await navigator.gpu?.requestAdapter();
			if (!gpu || gpu.info.isFallbackAdapter || !gpu.features.has('shader-f16')) throw new Error('Hardware WebGPU with shader-f16 is required.');
			async function decode(encoded: string) {
				const wav = Uint8Array.from(atob(encoded), (x) => x.charCodeAt(0));
				const clip = await new OfflineAudioContext(1, 1, 24000).decodeAudioData(wav.buffer);
				if (clip.numberOfChannels !== 1) throw new Error('Supply mono WAVs.');
				return clip.getChannelData(0);
			}
			const [question, voice] = await Promise.all([decode(args.input), decode(args.reference)]);
			if (voice.length < 72000 || voice.length > 180 * 24000) throw new Error('Supply a 3–180 second reference.');
			const module = '/src/lib/haru/settings.ts';
			const { defaultSettings: defaults } = await import(module) as { defaultSettings: typeof defaultSettings };
			const settings = { ...defaults(), seed: args.seed, maxFrames: args.frames,
				persona: 'Haru is a friendly English speaker. She speaks simply, warmly, and clearly.' };
			const worker = new Worker('/scripts/teacher-worker.ts', { type: 'module' });
			const step = (request: EngineRequest) => new Promise<{ teacher: TeacherStep; frame: HaruFrame }>((resolve, reject) => {
				let teacher: TeacherStep | undefined;
				worker.onerror = (event) => reject(new Error(event.message));
				worker.onmessage = ({ data }: MessageEvent<EngineReply | { kind: 'teacher'; step: TeacherStep }>) => {
					if (data.kind === 'error') reject(new Error(data.message));
					if (data.kind === 'teacher') teacher = data.step;
					if (data.kind === 'frame') {
						if (!teacher) reject(new Error('Missing teacher targets.'));
						else resolve({ teacher, frame: data.frame });
					}
				};
				worker.postMessage(request);
			});
			const steps = [];
			try {
				for (let t = 0; t < args.frames; t++) {
					const pcm = new Float32Array(3200);
					if (t) pcm.set(question.subarray((t - 1) * 3200, t * 3200));
					const { teacher, frame } = await step(t ? { kind: 'step', pcm } :
						{ kind: 'start', modelRoot: '/models/', settings, reference: voice });
					steps.push({ ...teacher, frame: frame.trace.frame, sampledId: frame.trace.tokenId,
						targetAudio: frame.trace.outputLatent, text: frame.text });
					if ((t + 1) % 40 === 0) console.info('[teacher] frames', t + 1);
				}
			} finally { worker.terminate(); }
			return { inputSamples: question.length, referenceSamples: voice.length,
				gpu: gpu.info.vendor + ' ' + gpu.info.architecture, settings, steps };
		}, { input: input.toString('base64'), reference: reference.toString('base64'), seed, frames });
		for (const [i, step] of result.steps.entries()) {
			assert.equal(step.frame, i + 1);
			assert.equal(step.soft.ids.length, 32);
			assert.equal(new Set(step.soft.ids).size, 32);
			assert.ok(step.soft.probabilities.every((p) => p >= 0 && p <= 1));
			assert.ok(Math.abs(step.soft.tailMass + step.soft.probabilities.reduce((a, b) => a + b, 0) - 1) < 1e-10);
			for (const v of [step.noise, step.targetAudio]) assert.ok(v.length === 64 && v.every(Number.isFinite));
			if (i) {
				assert.equal(step.context.length, 1);
				assert.equal(step.context[0].token, result.steps[i - 1].sampledId);
				assert.deepEqual(step.context[0].assistant, result.steps[i - 1].targetAudio);
				assert.ok(step.context[0].microphone?.length === 64 && step.context[0].microphone.every(Number.isFinite));
			}
		}
		const hash = (data: Buffer) => createHash('sha256').update(data).digest('hex');
		const report = { format: 'haru-teacher-v1', frameSamples: 3200, sampleRate: 24000, softTemperature: 1,
			inputSha256: hash(input), referenceSha256: hash(reference), modelFiles, browser: browser.version(), ...result };
		const scratch = await mkdtemp(join(dirname(values.out), '.haru-teacher-'));
		try {
			const staged = join(scratch, basename(values.out));
			await writeFile(staged, JSON.stringify(report) + '\n');
			await link(staged, values.out);
		} finally { await rm(scratch, { recursive: true, force: true }); }
		console.log(JSON.stringify({ frames, prefixPositions: result.steps[0].context.length, transcript: result.steps.map((step) => step.text).join(''), out: values.out }));
	} finally { await browser.close(); }
} finally { await server.close(); }
