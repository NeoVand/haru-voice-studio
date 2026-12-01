import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { VoiceSession, type SessionSnapshot } from './session';
import { defaultSettings } from './settings';
import type { HaruFrame } from './engine';

const log = vi.hoisted(() => ({
	models: 0,
	resets: 0,
	disposals: 0,
	audioClosures: 0,
	capture: undefined as ((pcm: Float32Array<ArrayBuffer>) => void) | undefined,
	processed: [] as Float32Array[],
	steps: 0
}));

function reply(): HaruFrame {
	return {
		audio: new Float32Array(3200), text: ' test', done: false,
		trace: {
			frame: ++log.steps, inputLatent: null, outputLatent: [], hidden: null,
			inputRms: 0, outputRms: 0, stepMs: null, tokenId: 0, token: ' test'
		}
	};
}

vi.mock('./audio', () => ({
	SAMPLE_RATE: 24000,
	DuplexAudio: class {
		activate() { return Promise.resolve(); }
		listen(onFrame: typeof log.capture) { log.capture = onFrame; return Promise.resolve(); }
		setMuted() {}
		setVolume() {}
		play() { return null; }
		close() { log.audioClosures++; }
	}
}));

vi.mock('./engine', () => ({
	HaruEngine: class {
		constructor() { log.models++; }
		start() { return Promise.resolve(reply()); }
		step(pcm: Float32Array) {
			log.processed.push(pcm);
			return new Promise<HaruFrame>(resolve => setTimeout(() => resolve(reply()), 145));
		}
		resetConversation() { log.resets++; return Promise.resolve(); }
		dispose() { log.disposals++; }
	}
}));

let voice: VoiceSession;
let doc: EventTarget & {hidden: boolean};
let updates: SessionSnapshot[];

beforeEach(() => {
	vi.useFakeTimers();
	Object.assign(log, { models: 0, resets: 0, disposals: 0, audioClosures: 0, steps: 0, capture: undefined, processed: [] });
	doc = Object.assign(new EventTarget(), { hidden: false });
	vi.stubGlobal('document', doc);
	vi.stubGlobal('window', { isSecureContext: true });
	vi.stubGlobal('navigator', { gpu: {}, mediaDevices: { getUserMedia() {} } });
	vi.stubGlobal('AudioContext', class {});
	vi.stubGlobal('AudioWorkletNode', class {});
	updates = [];
	voice = new VoiceSession(s => updates.push(s));
});

afterEach(() => {
	voice.dispose();
	vi.useRealTimers();
	vi.unstubAllGlobals();
});

describe('live call latency and model lifetime', () => {
	it('releases the microphone on stop, reuses warm weights and frees them after a minute', async () => {
		await voice.start(defaultSettings());
		voice.stop();
		expect(log.audioClosures).toBe(1);
		expect(log.resets).toBe(1);
		await vi.advanceTimersByTimeAsync(37_000);
		await voice.start({ ...defaultSettings(), name: 'Mina', seed: 123 });
		expect(log.models).toBe(1);
		await vi.advanceTimersByTimeAsync(35_000);
		expect(log.disposals).toBe(0);
		voice.stop();
		await vi.advanceTimersByTimeAsync(60_000);
		expect(log.disposals).toBe(1);
		await voice.start(defaultSettings());
		expect(log.models).toBe(2);
	});

	it('discards idle weights when the tab is hidden and active weights on teardown', async () => {
		await voice.start(defaultSettings());
		voice.stop();
		doc.hidden = true;
		doc.dispatchEvent(new Event('visibilitychange'));
		expect(log.disposals).toBe(1);
		doc.hidden = false;
		await voice.start(defaultSettings());
		expect(log.models).toBe(2);
		voice.dispose();
		expect(log.audioClosures).toBe(2);
		expect(log.disposals).toBe(2);
	});

	it('removes only interior silence in a short backlog and publishes once per generated frame', async () => {
		await voice.start(defaultSettings());
		const capture = log.capture!;
		const soft = () => new Float32Array(3200).fill(0.00002);
		const first = soft(), quietA = new Float32Array(3200), quietB = new Float32Array(3200);
		const quietC = new Float32Array(3200), quietD = new Float32Array(3200), last = soft();
		const before = updates.length;
		for (const pcm of [first, quietA, quietB, quietC, quietD, last]) capture(pcm);
		expect(updates.length).toBe(before);
		await vi.advanceTimersByTimeAsync(1000);
		expect(log.processed.length).toBe(4);
		expect(log.processed[0]).toBe(first);
		expect(log.processed[1]).toBe(quietA);
		expect(log.processed[2]).toBe(quietD);
		expect(log.processed[3]).toBe(last);
		expect(updates.length - before).toBe(4);
		expect(updates.at(-1)?.textDelta).toBe(' test');
	});

	it('keeps soft speech and short pauses during sustained backlog', async () => {
		await voice.start(defaultSettings());
		const softSpeech = Array.from({length: 26}, (_, j) => Float32Array.from(
			{length: 3200}, (_, i) => 0.00005 * Math.sin(2 * Math.PI * (160 + j) * i / 24_000)
		));
		softSpeech[8].fill(0);
		softSpeech[16].fill(0);
		for (const frame of softSpeech) log.capture!(frame);
		await vi.advanceTimersByTimeAsync(26 * 145);
		expect(log.processed.length).toBe(softSpeech.length);
		expect(log.processed.every((p, i) => p === softSpeech[i])).toBe(true);
	});
});
