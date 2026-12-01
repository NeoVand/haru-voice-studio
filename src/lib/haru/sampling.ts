import type { HaruSettings } from './settings';

export const PAD = 248076,
	EOP = 248071,
	EOS = 248044;
const special = new Set([PAD, EOP, EOS]);

export class Sampler {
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

	token(logits: Float32Array, stream: Float32Array, forceText: boolean) {
		const s = this.settings;
		this.penalize(logits);
		logits[PAD] = stream[0];
		logits[EOP] = stream[1] + s.eopBias;
		if (forceText) for (const id of special) logits[id] = -Infinity;
		let best = 0;
		for (let i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
		if (!Number.isFinite(logits[best]))
			throw new Error('The GPU produced invalid model scores. Restart the conversation.');
		let result = best;
		if (s.temperature > 0) {
			// Keep the cheapest common case linear in vocabulary size. Most
			// candidates fall below the top-k threshold without an insertion.
			let ids: number[];
			if (s.topK > 0 && s.topK <= 128) {
				ids = [];
				for (let i = 0; i < logits.length; i++) {
					if (ids.length === s.topK && logits[i] <= logits[ids[ids.length - 1]]) continue;
					let j = ids.length;
					while (j > 0 && logits[i] > logits[ids[j - 1]]) j--;
					ids.splice(j, 0, i);
					if (ids.length > s.topK) ids.pop();
				}
			} else {
				ids = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
				if (s.topK) ids.length = Math.min(ids.length, s.topK);
			}
			const prob = ids.map((i) => Math.exp((logits[i] - logits[best]) / s.temperature));
			let total = prob.reduce((a, b) => a + b, 0);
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
