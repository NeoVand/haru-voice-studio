// AudioWorklet globals live on the browser's audio rendering thread.
declare const sampleRate: number;
declare class AudioWorkletProcessor {
	readonly port: MessagePort;
}
declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void;

const TARGET_RATE = 24_000;
const FRAME_SAMPLES = 3_200;
const TAPS = 40;
const PHASES = 128;

// A band-limited resampler handles native 44.1/48 kHz devices as well as
// fractional ratios. The filter and sample position persist across render quanta.
function makeFilter(inputRate: number) {
	const cutoff = Math.min(1, TARGET_RATE / inputRate) * 0.94;
	return Array.from({ length: PHASES }, (_, phase) => {
		const kernel = new Float32Array(TAPS);
		let sum = 0;
		for (let i = 0; i < TAPS; i++) {
			const x = i - (TAPS - 1) / 2 - phase / PHASES;
			const angle = Math.PI * cutoff * x;
			const sinc = angle === 0 ? 1 : Math.sin(angle) / angle;
			const window = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (TAPS - 1));
			sum += kernel[i] = cutoff * sinc * window;
		}
		for (let i = 0; i < TAPS; i++) kernel[i] /= sum;
		return kernel;
	});
}

class HaruCapture extends AudioWorkletProcessor {
	private readonly kernels = makeFilter(sampleRate);
	private readonly ring = new Float32Array(TAPS * 2);
	private ringIndex = 0;
	private inputIndex = 0;
	private nextOutput = 0;
	private frame = new Float32Array(FRAME_SAMPLES);
	private used = 0;

	process(inputs: Float32Array[][]) {
		const samples = inputs[0]?.[0];
		if (!samples) return true;
		for (const value of samples) {
			// Duplicate the ring to make each dot product a contiguous read.
			this.ring[this.ringIndex] = this.ring[this.ringIndex + TAPS] = value;
			this.ringIndex = (this.ringIndex + 1) % TAPS;
			while (this.nextOutput < this.inputIndex + 1) {
				const fraction = Math.max(0, this.nextOutput - this.inputIndex);
				const kernel = this.kernels[Math.min(PHASES - 1, Math.floor(fraction * PHASES))];
				let output = 0;
				for (let i = 0; i < TAPS; i++) output += this.ring[this.ringIndex + i] * kernel[i];
				this.frame[this.used++] = output;
				if (this.used === FRAME_SAMPLES) {
					this.port.postMessage(this.frame, [this.frame.buffer]);
					this.frame = new Float32Array(FRAME_SAMPLES);
					this.used = 0;
				}
				this.nextOutput += sampleRate / TARGET_RATE;
			}
			this.inputIndex++;
		}
		return true;
	}
}

registerProcessor('haru-capture', HaruCapture);
