import { PlayoutClock } from './playout';
import { extendSpeechBlock } from './speech-stretch';
import captureModule from './capture.worklet?worker&url';

export const SAMPLE_RATE = 24_000;
export const FRAME_SAMPLES = 3_200;

export interface VoiceReference {
	name: string;
	duration: number;
	samples: Float32Array<ArrayBuffer>;
}

export async function readVoiceReference(file: File): Promise<VoiceReference> {
	const decoder = new OfflineAudioContext(1, 1, SAMPLE_RATE);
	let buffer: AudioBuffer;
	try {
		buffer = await decoder.decodeAudioData(await file.arrayBuffer());
	} catch {
		throw new Error('This audio file could not be read. Try a WAV or MP3 clip.');
	}
	if (buffer.duration < 3 || buffer.duration > 180) {
		throw new Error('Choose a voice clip between 3 seconds and 3 minutes long.');
	}
	const mono = new Float32Array(buffer.length);
	for (let i = 0; i < buffer.numberOfChannels; i++) {
		const channel = buffer.getChannelData(i);
		for (let j = 0; j < mono.length; j++) mono[j] += channel[j] / buffer.numberOfChannels;
	}

	// Match Haru's reference preparation: trim quiet 20 ms windows at -45 dBFS
	// and keep a 200 ms margin at each end of the voiced region.
	const windowSize = SAMPLE_RATE / 50;
	const threshold = 10 ** (-45 / 10);
	let first = -1;
	let last = 0;
	for (let offset = 0; offset + windowSize <= mono.length; offset += windowSize) {
		let power = 0;
		for (let i = offset; i < offset + windowSize; i++) power += mono[i] ** 2;
		if (power / windowSize > threshold) {
			if (first < 0) first = offset;
			last = offset + windowSize;
		}
	}
	if (first < 0) throw new Error('This clip is silent. Choose a clip with clear speech.');
	const margin = SAMPLE_RATE / 5;
	const samples = mono.slice(Math.max(0, first - margin), Math.min(mono.length, last + margin));
	return { name: file.name, duration: samples.length / SAMPLE_RATE, samples };
}

export function microphoneError(cause: unknown): string {
	if (cause instanceof DOMException) {
		switch (cause.name) {
			case 'NotAllowedError':
			case 'SecurityError':
				return 'Microphone access is blocked. Allow it in your browser’s site settings and try again.';
			case 'NotFoundError':
			case 'OverconstrainedError':
				return 'No microphone was found. Connect one and try again.';
			case 'NotReadableError':
				return 'Your microphone is busy or unavailable. Check your audio input and try again.';
		}
	}
	return cause instanceof Error ? cause.message : 'The microphone could not start. Check your audio input and try again.';
}

export class DuplexAudio {
	private readonly context = new AudioContext({ latencyHint: 'interactive' });
	private readonly gain = this.context.createGain();
	private capture?: AudioWorkletNode;
	private mic?: MediaStreamAudioSourceNode;
	private stream?: MediaStream;
	private ended = false;
	private muted = false;
	private readonly playout = new PlayoutClock();
	private onDrain?: () => void;
	private lastPlayback?: AudioBufferSourceNode;

	constructor() {
		this.gain.connect(this.context.destination);
	}

	// Call from the start-button gesture so model downloads can run afterward.
	activate() {
		return this.context.resume();
	}

	async listen(onFrame: (pcm: Float32Array<ArrayBuffer>) => void, onFailure: (message: string) => void) {
		await this.context.audioWorklet.addModule(captureModule);
		if (this.ended) return;
		const stream = await navigator.mediaDevices.getUserMedia({
			audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
		});
		if (this.ended) {
			for (const track of stream.getTracks()) track.stop();
			return;
		}
		this.stream = stream;
		for (const track of stream.getAudioTracks()) {
			track.enabled = !this.muted;
			track.onended = () => onFailure('Your microphone disconnected. Reconnect it and start a new session.');
		}
		this.capture = new AudioWorkletNode(this.context, 'haru-capture', {
			channelCount: 1,
			channelCountMode: 'explicit',
			numberOfInputs: 1,
			numberOfOutputs: 0
		});
		this.capture.port.onmessage = (event: MessageEvent<Float32Array<ArrayBuffer>>) => {
			if (!this.ended) onFrame(this.muted ? new Float32Array(FRAME_SAMPLES) : event.data);
		};
		this.capture.onprocessorerror = () => onFailure('Audio capture stopped. Check your microphone and try again.');
		this.mic = this.context.createMediaStreamSource(stream);
		this.mic.connect(this.capture);
	}

	play(samples: Float32Array, rms: number) {
		if (this.ended || !samples.length) return;
		let rendered = samples;
		const { start, health } = this.playout.schedule(this.context.currentTime, samples.length / SAMPLE_RATE, rms, (seconds) => {
			rendered = extendSpeechBlock(samples, Math.round(seconds * SAMPLE_RATE));
			return (rendered.length - samples.length) / SAMPLE_RATE;
		});
		const buffer = this.context.createBuffer(1, rendered.length, SAMPLE_RATE);
		buffer.getChannelData(0).set(rendered);
		const source = this.context.createBufferSource();
		source.buffer = buffer;
		source.connect(this.gain);
		source.start(start);
		this.lastPlayback = source;
		source.onended = () => {
			source.disconnect();
			if (this.lastPlayback === source) {
				this.lastPlayback = undefined;
				this.onDrain?.();
			}
		};
		return health;
	}

	finishPlayback(onDrain: () => void) {
		if (!this.lastPlayback) onDrain();
		else this.onDrain = onDrain;
	}

	setMuted(muted: boolean) {
		this.muted = muted;
		for (const track of this.stream?.getAudioTracks() ?? []) track.enabled = !muted;
	}

	setVolume(volume: number) {
		this.gain.gain.setTargetAtTime(Math.max(0, Math.min(1, volume)), this.context.currentTime, 0.015);
	}

	close() {
		if (this.ended) return;
		this.ended = true;
		this.onDrain = undefined;
		for (const track of this.stream?.getTracks() ?? []) {
			track.onended = null;
			track.stop();
		}
		this.mic?.disconnect();
		this.capture?.disconnect();
		this.capture?.port.close();
		this.gain.disconnect();
		void this.context.close().catch(() => {});
	}
}
