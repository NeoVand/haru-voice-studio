import type { HaruSettings } from './settings';

export const PAD = 248076,
	EOP = 248071,
	EOS = 248044;
const special = new Set([PAD, EOP, EOS]);

// Order IEEE-754 float scores by descending value with a stable two-pass radix sort.
// Equal scores retain their vocabulary order, including either representation of zero.
class VocabularyOrder {
	private keys: Uint32Array;
	private work: Uint32Array;
	private ordered: Uint32Array;
	private counts = new Uint32Array(65536);

	constructor(readonly length: number) {
		this.keys = new Uint32Array(length);
		this.work = new Uint32Array(length);
		this.ordered = new Uint32Array(length);
	}

	private offsets() {
		let start = 0;
		for (let i = 0; i < this.counts.length; i++) {
			const size = this.counts[i];
			this.counts[i] = start;
			start += size;
		}
	}

	sort(logits: Float32Array, limit: number) {
		const bits = new Uint32Array(logits.buffer, logits.byteOffset, logits.length);
		const { counts, keys, work, ordered } = this;
		counts.fill(0);
		for (let i = 0; i < bits.length; i++) {
			const score = bits[i];
			// Negative numbers already have increasing bit patterns in descending numerical order.
			const key = score === 0x80000000 ? 0x7fffffff : score ^ (score >>> 31 ? 0 : 0x7fffffff);
			keys[i] = key;
			counts[key & 65535]++;
		}
		this.offsets();
		for (let i = 0; i < keys.length; i++) work[counts[keys[i] & 65535]++] = i;
		counts.fill(0);
		for (let i = 0; i < keys.length; i++) counts[keys[i] >>> 16]++;
		this.offsets();
		for (let i = 0; i < work.length; i++) {
			const id = work[i];
			ordered[counts[keys[id] >>> 16]++] = id;
		}
		return ordered.subarray(0, limit || logits.length);
	}
}

export class Sampler {
	private order?: VocabularyOrder;
	private probabilities = new Float64Array(0);
	private seed: number;
	private history: number[] = [];
	private gaussian: number | null = null;
	constructor(private settings: HaruSettings) {
		this.seed = settings.seed ?? crypto.getRandomValues(new Uint32Array(1))[0];
	}

	private uniform() {
		this.seed = (this.seed + 0x6d2b79f5) >>> 0;
		let x = Math.imul(this.seed ^ (this.seed >>> 15), 1 | this.seed);
		x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
		return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
	}

	normal() {
		if (this.gaussian !== null) {
			const value = this.gaussian;
			this.gaussian = null;
			return value;
		}
		const radius = Math.sqrt(-2 * Math.log(1 - this.uniform()));
		const angle = 2 * Math.PI * this.uniform();
		this.gaussian = radius * Math.sin(angle);
		return radius * Math.cos(angle);
	}

	private penalize(logits: Float32Array) {
		const h = this.history,
			s = this.settings;
		if (!s.dryEnabled || h.length < s.dryAllowedLength) return;
		const longest = new Map<number, number>();
		const end = h.length - 1;
		for (let j = end - 1; j >= Math.max(0, end - s.dryLookback); j--) {
			if (h[j] !== h[end]) continue;
			let length = 1;
			while (length < s.dryMaxMatchLength && j >= length && h[j - length] === h[end - length]) length++;
			if (length >= s.dryAllowedLength)
				longest.set(h[j + 1], Math.max(length, longest.get(h[j + 1]) ?? 0));
		}
		for (const [id, length] of longest) {
			logits[id] -= Math.min(
				s.dryMaxPenalty,
				s.dryMultiplier * s.dryBase ** (length - s.dryAllowedLength)
			);
		}
	}

	private candidates(logits: Float32Array, k: number) {
		if (k === 1) {
			let best = 0;
			for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
			return [best];
		}
		if (k === 0 || k > 128) {
			if (this.order?.length !== logits.length) this.order = new VocabularyOrder(logits.length);
			return this.order.sort(logits, k);
		}
		// For the usual short list, most scores fall below the running threshold.
		const ids: number[] = [];
		let threshold = -Infinity;
		for (let i = 0; i < logits.length; i++) {
			const score = logits[i];
			if (ids.length === k && score <= threshold) continue;
			let j = ids.length;
			while (j > 0 && score > logits[ids[j - 1]]) j--;
			ids.splice(j, 0, i);
			if (ids.length > k) ids.pop();
			if (ids.length === k) threshold = logits[ids[k - 1]];
		}
		return ids;
	}

	token(logits: Float32Array, stream: Float32Array, forceText: boolean) {
		const s = this.settings;
		this.penalize(logits);
		logits[PAD] = stream[0];
		logits[EOP] = stream[1] + s.eopBias;
		if (forceText) for (const id of special) logits[id] = -Infinity;
		const ids = this.candidates(logits, s.temperature > 0 ? s.topK : 1);
		const best = ids[0];
		if (!Number.isFinite(logits[best]))
			throw new Error('The GPU produced invalid model scores. Restart the conversation.');
		let result = best;
		if (s.temperature > 0) {
			if (this.probabilities.length < ids.length) this.probabilities = new Float64Array(ids.length);
			const prob = this.probabilities.subarray(0, ids.length);
			let total = 0;
			for (let i = 0; i < ids.length; i++) {
				prob[i] = Math.exp((logits[ids[i]] - logits[best]) / s.temperature);
				total += prob[i];
			}
			if (s.topP > 0 && s.topP < 1) {
				const cutoff = s.topP * total;
				total = 0;
				for (const p of prob) {
					total += p;
					if (total >= cutoff) break;
				}
			}
			let value = this.uniform() * total;
			for (let i = 0; i < ids.length; i++) {
				value -= prob[i];
				if (value < 0) {
					result = ids[i];
					break;
				}
			}
		}
		if (s.dryEnabled && !special.has(result)) {
			this.history.push(result);
			if (this.history.length > s.dryLookback + s.dryMaxMatchLength + 1) this.history.shift();
		}
		return result;
	}
}
