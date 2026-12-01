// This graph has 34 finite causal convolutions. Channel normalization and the MLPs
// operate independently at each time position. Starting at span=stride=1, each
// convolution adds (kernel - 1) * stride to span, then multiplies stride by its hop.
// Including every residual branch gives span=188762 at a final stride of 3200.
const graphDigest = '83bb66d359c42c892ef7dfede1006bf404933bc2d635910741b7580b828b6f2b';
const contextFrames = Math.ceil(188762 / 3200);

export async function knownEncoder(graph: ArrayBuffer) {
	const digest = await crypto.subtle.digest('SHA-256', graph);
	const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
	return hex === graphDigest;
}

export class EncoderSilence {
	private consecutive = 0;
	private mean: Float32Array | null = null;

	reset() {
		this.consecutive = 0;
		this.mean = null;
	}

	async encode(pcm: Float32Array, run: () => Promise<Float32Array>) {
		const bits = new Uint32Array(pcm.buffer, pcm.byteOffset, pcm.length);
		if (bits.some((sample) => sample !== 0)) {
			this.reset();
			return run();
		}
		if (this.mean) return this.mean;
		const mean = await run();
		// All the input visible to every next-state buffer is now positive zero.
		if (++this.consecutive === contextFrames) this.mean = mean;
		return mean;
	}
}
