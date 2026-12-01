import { resolve } from '$app/paths';
import type { HaruSettings } from './settings';
import type { HaruTrace } from './trace';

export interface HaruFrame {
	audio: Float32Array<ArrayBuffer>;
	text: string;
	done: boolean;
	trace: HaruTrace;
}

export type EngineRequest =
	| { kind: 'start'; settings: HaruSettings; reference?: Float32Array; modelRoot: string }
	| { kind: 'step'; pcm: Float32Array };

export type EngineReply =
	| { kind: 'progress'; message: string; fraction: number | null }
	| { kind: 'frame'; frame: HaruFrame }
	| { kind: 'error'; message: string };

/** A single conversation owns one worker, including its GPU sessions and caches. */
export class HaruEngine {
	private worker: Worker | null = null;
	private pending: { resolve: (value: HaruFrame) => void; reject: (reason: Error) => void } | null =
		null;

	constructor(private progress: (message: string, fraction: number | null) => void) {}

	start(settings: HaruSettings, reference?: Float32Array) {
		if (this.worker) throw new Error('This conversation has already started.');
		const worker = (this.worker = new Worker(new URL('./worker.ts', import.meta.url), {
			type: 'module'
		}));
		worker.onmessage = ({ data }: MessageEvent<EngineReply>) => {
			if (data.kind === 'progress') {
				this.progress(data.message, data.fraction);
				return;
			}
			const pending = this.pending;
			this.pending = null;
			if (data.kind === 'frame') pending?.resolve(data.frame);
			else pending?.reject(new Error(data.message));
		};
		worker.onerror = (event) => {
			this.pending?.reject(
				new Error(
					event.message || 'The browser stopped Haru. Close other GPU-intensive tabs and try again.'
				)
			);
			this.dispose();
		};
		return this.request({
			kind: 'start',
			settings: { ...settings },
			reference,
			modelRoot: new URL(resolve('/'), document.baseURI).pathname.replace(/\/?$/, '/') + 'models/'
		});
	}

	step(pcm: Float32Array) {
		if (pcm.length !== 3200) throw new Error('Haru expects microphone frames of 3,200 samples.');
		return this.request({ kind: 'step', pcm });
	}

	private request(data: EngineRequest): Promise<HaruFrame> {
		if (!this.worker || this.pending)
			throw new Error('The conversation is unavailable or processing a frame.');
		const worker = this.worker;
		return new Promise((resolve, reject) => {
			this.pending = { resolve, reject };
			try {
				worker.postMessage(data);
			} catch (error) {
				this.pending = null;
				reject(error instanceof Error ? error : new Error(String(error)));
			}
		});
	}

	dispose() {
		this.worker?.terminate();
		this.worker = null;
		this.pending?.reject(new Error('Conversation ended.'));
		this.pending = null;
	}
}
