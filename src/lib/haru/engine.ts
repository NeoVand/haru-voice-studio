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
	| { kind: 'step'; pcm: Float32Array }
	| { kind: 'reset' };

export type EngineReply =
	| { kind: 'progress'; message: string; fraction: number | null }
	| { kind: 'frame'; frame: HaruFrame }
	| { kind: 'error'; message: string };

/** The worker owns model weights and a single active conversation. */
export class HaruEngine {
	private worker: Worker | null = null;
	private compactCodec = false;
	private pending: { resolve: (value: HaruFrame) => void; reject: (reason: Error) => void } | null =
		null;
	private lastFrame?: Promise<HaruFrame>;

	constructor(private progress: (message: string, fraction: number | null) => void) {}

	start(settings: HaruSettings, reference?: Float32Array) {
		const compactCodec = Boolean(import.meta.env.VITE_HARU_MODEL_BASE_URL && settings.compactCodec);
		if (this.worker && !this.pending && this.compactCodec !== compactCodec) this.dispose();
		if (!this.worker) {
			this.open();
			this.compactCodec = compactCodec;
		}
		return this.request({
			kind: 'start',
			settings: { ...settings },
			reference,
			modelRoot: new URL(resolve('/'), document.baseURI).pathname.replace(/\/?$/, '/') + 'models/'
		});
	}

	private open() {
		const worker = new Worker(new URL('./worker.ts', import.meta.url), {
			type: 'module'
		});
		this.worker = worker;
		worker.onmessage = ({ data }: MessageEvent<EngineReply>) => {
			if (this.worker !== worker) return;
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
			if (this.worker !== worker) return;
			this.pending?.reject(
				new Error(
					event.message || 'The browser stopped Haru. Close other GPU-intensive tabs and try again.'
				)
			);
			this.dispose();
		};
	}

	step(pcm: Float32Array, transfer = false) {
		if (pcm.length !== 3200) throw new Error('Haru expects microphone frames of 3,200 samples.');
		return this.request({ kind: 'step', pcm }, transfer && pcm.buffer instanceof ArrayBuffer ? [pcm.buffer] : []);
	}

	private request(data: EngineRequest, transfer: Transferable[] = []): Promise<HaruFrame> {
		if (!this.worker || this.pending)
			throw new Error('The conversation is unavailable or processing a frame.');
		const worker = this.worker;
		this.lastFrame = new Promise((resolve, reject) => {
			this.pending = { resolve, reject };
			try {
				worker.postMessage(data, transfer);
			} catch (error) {
				this.pending = null;
				reject(error instanceof Error ? error : new Error(String(error)));
			}
		});
		return this.lastFrame;
	}

	async resetConversation() {
		// A stop can arrive halfway through an ONNX run. Release its tensors after
		// the last reply. FIFO worker messages guarantee reset precedes a new start.
		await this.lastFrame;
		this.lastFrame = undefined;
		this.worker?.postMessage({ kind: 'reset' } satisfies EngineRequest);
	}

	dispose() {
		this.worker?.terminate();
		this.worker = null;
		this.pending?.reject(new Error('Conversation ended.'));
		this.pending = null;
		this.lastFrame = undefined;
	}
}
