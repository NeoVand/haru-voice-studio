import { DuplexAudio, microphoneError, SAMPLE_RATE, type VoiceReference } from './audio';
import { HaruEngine, type HaruFrame } from './engine';
import type { HaruSettings } from './settings';
import { audioEnvelope, type HaruTrace } from './trace';
import type { PlaybackHealth } from './playout';

export interface SessionSnapshot {
	phase: 'idle' | 'loading' | 'connecting' | 'live' | 'error';
	status: string;
	progress: number | null;
	level: number;
	textDelta: string;
	muted: boolean;
	error: string | null;
	trace: HaruTrace | null;
	playback: PlaybackHealth | null;
}

export const initialSession: SessionSnapshot = {
	phase: 'idle', status: 'Ready to start', progress: null,
	level: 0, textDelta: '', muted: false, error: null, trace: null, playback: null
};

interface Call {
	audio: DuplexAudio;
	engine: HaruEngine;
	queue: { pcm: Float32Array<ArrayBuffer>; level: number }[];
	processing: boolean;
	finished: boolean;
	level: number;
}

function levelOf(pcm: Float32Array) {
	let energy = 0;
	for (const value of pcm) energy += value * value;
	return Math.min(1, Math.sqrt(energy / pcm.length) * 7);
}

/** Find a quiet frame with quieter-than-threshold audio on both sides. */
function insidePause(queue: Call['queue'], nextLevel: number, threshold: number) {
	return queue.findIndex((item, i) => i > 0 && item.level <= threshold &&
		queue[i - 1].level <= threshold && (queue[i + 1]?.level ?? nextLevel) <= threshold);
}

export class VoiceSession {
	private state = { ...initialSession };
	private call: Call | null = null;
	private standby?: { engine: HaruEngine; ready: Promise<void>; timer: ReturnType<typeof setTimeout> };
	private volume = 1;
	private disposed = false;
	private change: (snapshot: SessionSnapshot) => void;

	constructor(change: (snapshot: SessionSnapshot) => void) {
		this.change = change;
	}

	private update(patch: Partial<SessionSnapshot>) {
		this.state = { ...this.state, textDelta: '', ...patch };
		if (!this.disposed) this.change(this.state);
	}

	async start(settings: HaruSettings, reference: VoiceReference | null = null) {
		if (this.disposed || this.call) return;
		let owner: Call | undefined;
		try {
			if (!window.isSecureContext) throw new Error('Open Haru on localhost or HTTPS to enable the microphone and WebGPU.');
			if (!navigator.gpu) throw new Error('WebGPU is unavailable. Open Haru in a current browser with WebGPU and hardware acceleration enabled.');
			if (!navigator.mediaDevices?.getUserMedia || typeof AudioContext === 'undefined' || typeof AudioWorkletNode === 'undefined') {
				throw new Error('This browser cannot capture microphone audio. Open Haru in a browser with Web Audio and microphone support.');
			}
			const audio = new DuplexAudio();
			let engine: HaruEngine;
			const standby = this.takeStandby();
			try {
				engine = standby?.engine ?? new HaruEngine((status, progress) => {
					if (this.call?.engine === engine) this.update({ status, progress });
				});
			} catch (cause) {
				audio.close();
				throw cause;
			}
			const call: Call = { audio, engine, queue: [], processing: false, finished: false, level: 0 };
			owner = this.call = call;
			this.update({ phase: 'loading', status: 'Preparing Haru', progress: null, error: null, level: 0, trace: null, playback: null });
			audio.setVolume(this.volume);
			audio.setMuted(this.state.muted);
			await audio.activate();
			await standby?.ready;
			if (this.call !== call) return;
			const limit = Math.floor(settings.referenceSeconds * SAMPLE_RATE);
			const samples = reference && limit > 0 ? reference.samples.slice(-limit) : undefined;
			const first = await engine.start(settings, samples);
			if (this.call !== call) return;
			this.update({ phase: 'connecting', status: 'Waiting for microphone access', progress: null });
			try {
				await audio.listen(
					(pcm) => this.receive(call, pcm),
					(message) => { if (this.call === call) this.fail(message); }
				);
			} catch (cause) {
				throw new Error(microphoneError(cause), { cause });
			}
			if (this.call !== call) return;
			this.update({ phase: 'live', status: 'Listening', progress: null });
			this.play(call, first);
		} catch (cause) {
			if (!this.disposed && (!owner || this.call === owner)) {
				this.fail(cause instanceof Error ? cause.message : 'Haru could not start. Try again.');
			}
		}
	}

	private receive(call: Call, pcm: Float32Array<ArrayBuffer>) {
		if (this.call !== call || call.finished || this.state.phase !== 'live') return;
		const level = this.state.muted ? 0 : levelOf(pcm);
		const queue = call.queue;
		if (queue.length >= 3) {
			// Trim only the interior of exact digital silence while we can still
			// hold all speech. Both pause edges and quiet consonants reach Haru.
			let drop = insidePause(queue, level, 0);
			if (drop < 0 && queue.length >= 12) {
				// Recover from prolonged overload at a trough well below nearby sound.
				// At the four-second hard limit drop the quietest audio first.
				let quietest = 0, loudest = level;
				for (let i = 0; i < queue.length; i++) {
					if (queue[i].level < queue[quietest].level) quietest = i;
					loudest = Math.max(loudest, queue[i].level);
				}
				drop = insidePause(queue, level, Math.min(0.04, loudest / 16));
				if (drop < 0 && queue.length >= 30) drop = queue[quietest].level < 0.04 ? quietest : 0;
			}
			if (drop >= 0) queue.splice(drop, 1);
		}
		queue.push({ pcm, level });
		call.level = level;
		if (!call.processing) void this.processFrames(call);
	}

	private async processFrames(call: Call) {
		call.processing = true;
		try {
			while (this.call === call && !call.finished && call.queue.length) {
				const { pcm } = call.queue.shift()!;
				const inputEnvelope = audioEnvelope(pcm);
				const frame = await call.engine.step(pcm, true);
				if (this.call !== call) return;
				this.play(call, frame, inputEnvelope);
			}
		} catch (cause) {
			if (this.call === call) this.fail(cause instanceof Error ? cause.message : 'Inference stopped. Start a new session to reconnect.');
		} finally {
			call.processing = false;
		}
	}

	private play(call: Call, frame: HaruFrame, inputEnvelope?: number[]) {
		const playback = call.audio.play(frame.audio, frame.trace.outputRms) ?? null;
		const trace = { ...frame.trace, inputEnvelope, outputEnvelope: audioEnvelope(frame.audio) };
		this.update({ playback, trace, textDelta: frame.text, level: call.level,
			status: call.queue.length >= 12 ? 'GPU is catching up' : 'Listening' });
		if (frame.done) {
			call.finished = true;
			call.audio.finishPlayback(() => {
				if (this.call === call) this.stop();
			});
		}
	}

	setMuted(muted: boolean) {
		this.call?.audio.setMuted(muted);
		if (muted && this.call) {
			this.call.queue.length = 0;
			this.call.level = 0;
		}
		this.update({ muted, level: 0 });
	}

	setVolume(volume: number) {
		if (!Number.isFinite(volume)) return;
		this.volume = Math.max(0, Math.min(1, volume));
		this.call?.audio.setVolume(this.volume);
	}

	private takeStandby() {
		const standby = this.standby;
		if (standby) {
			clearTimeout(standby.timer);
			document.removeEventListener('visibilitychange', this.onVisibilityChange);
			this.standby = undefined;
		}
		return standby;
	}

	private onVisibilityChange = () => {
		if (document.hidden) this.takeStandby()?.engine.dispose();
	};

	private release(keepWeights = false) {
		const call = this.call;
		this.call = null;
		if (!call) return;
		call.queue.length = 0;
		call.audio.close();
		if (keepWeights && !document.hidden) {
			const ready = call.engine.resetConversation().catch(() => call.engine.dispose());
			const timer = setTimeout(() => this.takeStandby()?.engine.dispose(), 60_000);
			this.standby = { engine: call.engine, ready, timer };
			document.addEventListener('visibilitychange', this.onVisibilityChange);
		} else call.engine.dispose();
	}

	private fail(error: string) {
		this.release();
		this.update({ phase: 'error', error, status: 'Session unavailable', progress: null, level: 0 });
	}

	stop() {
		this.release(this.state.phase === 'live');
		this.update({ phase: 'idle', status: 'Session ended', error: null, progress: null, level: 0 });
	}

	dispose() {
		this.disposed = true;
		this.takeStandby()?.engine.dispose();
		this.release();
	}
}
