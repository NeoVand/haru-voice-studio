/** One 133 ms position in the duplex stream. Frame 1 has no microphone input. */
export interface HaruTrace {
	frame: number;
	inputLatent: number[] | null;
	outputLatent: number[];
	/** RMS of 40 consecutive values in each of 64 groups of the final LM hidden state. */
	hidden: number[] | null;
	inputRms: number | null;
	outputRms: number;
	/** End-to-end worker step, excluding model load, card and reference prefill. */
	stepMs: number | null;
	tokenId: number;
	token: string;
}

export function rms(values: Float32Array) {
	let squares = 0;
	for (const x of values) squares += x * x;
	return Math.sqrt(squares / values.length);
}

export function hiddenGroups(values: Float32Array) {
	const groups = 64, width = values.length / groups;
	if (!Number.isInteger(width) || !width) return null;
	const result: number[] = [];
	for (let i = 0; i < values.length; i += width) result.push(rms(values.subarray(i, i + width)));
	return result;
}
