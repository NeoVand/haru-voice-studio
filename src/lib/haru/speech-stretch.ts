const quietPower = 0.003 ** 2;

function similarity(pcm: Float32Array, anchor: number, lag: number, width: number, stride: number) {
	let dot = 0;
	let energy = 0;
	for (let i = anchor; i < anchor + width; i += stride) {
		const a = pcm[i];
		const b = pcm[i - lag];
		dot += a * b;
		energy += a * a + b * b;
	}
	// Normalized correlation with an additional penalty for mismatched loudness.
	return energy ? 2 * dot / energy : 1;
}

/** A plosive between two matching windows would otherwise be heard twice. */
function hasTransient(energy: Float64Array, start: number, end: number, joinPower: number) {
	const limit = 4 * Math.max(quietPower, joinPower);
	for (let i = start; i < end; i += 48) {
		const next = Math.min(i + 48, end);
		if (energy[next] - energy[i] > limit * (next - i)) return true;
	}
	return false;
}

/**
 * Extend one 24 kHz voiced PCM block under playout pressure. A short crossfade
 * into earlier, phase-matched audio repeats only the chosen number of samples.
 * Neither edge moves relative to its neighbouring blocks.
 */
export function extendSpeechBlock(samples: Float32Array, requestedExtraSamples: number): Float32Array {
	const length = samples.length;
	if (length < 256 || !Number.isFinite(requestedExtraSamples) || requestedExtraSamples < 0.5) return samples;

	// For Haru's 3,200-sample frames this permits 128–576 samples (5.3–24 ms).
	const shortest = Math.min(128, Math.ceil(length * 0.04));
	const longest = Math.min(576, Math.floor(length * 0.18));
	const target = Math.max(shortest, Math.min(longest, Math.round(requestedExtraSamples)));
	const width = Math.min(192, Math.floor(length / 12));
	const margin = Math.floor(length * 0.12);
	const first = Math.max(longest + margin, Math.floor(length * 0.29));
	const last = Math.min(length - width - margin, Math.ceil(length * 0.79));
	const anchorStep = Math.max(8, Math.round(length * 60 / 3200));
	const minLag = Math.max(shortest, target - 240);
	const maxLag = Math.min(longest, target + 240);

	const energy = new Float64Array(length + 1);
	for (let i = 0; i < length; i++) {
		if (!Number.isFinite(samples[i])) return samples;
		energy[i + 1] = energy[i] + samples[i] * samples[i];
	}
	if (energy[length] === 0) return new Float32Array(length + target);

	let bestScore = -Infinity;
	let bestAnchor = 0;
	let bestLag = 0;
	function consider(anchor: number, lag: number) {
		const distanceCost = 0.18 * Math.abs(lag - target) / longest;
		if (1 - distanceCost <= bestScore) return;

		const powerA = (energy[anchor + width] - energy[anchor]) / width;
		const powerB = (energy[anchor - lag + width] - energy[anchor - lag]) / width;
		const joinPower = Math.max(powerA, powerB);
		let match = 1;
		if (joinPower > quietPower) {
			if (similarity(samples, anchor, lag, width, 4) < 0.86) return;
			match = similarity(samples, anchor, lag, width, 1);
			if (match < 0.90) return;
		}
		const score = match - distanceCost;
		if (score <= bestScore || hasTransient(energy, anchor - lag, anchor + width, joinPower)) return;
		bestScore = score;
		bestAnchor = anchor;
		bestLag = lag;
	}

	for (let anchor = first; anchor <= last && bestScore < 1; anchor += anchorStep) {
		consider(anchor, target);
		for (let lag = minLag; lag <= maxLag; lag += 4) consider(anchor, lag);
		consider(anchor, maxLag);
	}
	if (!bestLag) return samples;

	// Refine the best coarse lag to single-sample pitch alignment.
	const coarseLag = bestLag;
	for (let lag = Math.max(minLag, coarseLag - 3); lag <= Math.min(maxLag, coarseLag + 3); lag++) {
		consider(bestAnchor, lag);
	}
	const output = new Float32Array(length + bestLag);
	output.set(samples.subarray(0, bestAnchor));
	for (let i = 0; i < width; i++) {
		const t = i / (width - 1);
		// Smoothstep has zero slope at each join.
		const mix = t * t * (3 - 2 * t);
		output[bestAnchor + i] = samples[bestAnchor + i] * (1 - mix) + samples[bestAnchor - bestLag + i] * mix;
	}
	output.set(samples.subarray(bestAnchor + width - bestLag), bestAnchor + width);
	return output;
}
