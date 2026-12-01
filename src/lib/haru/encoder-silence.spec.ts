import { describe, expect, it } from 'vitest';
import { EncoderSilence } from './encoder-silence';

describe('the finite-context encoder during exact digital silence', () => {
	it('retains the settled mean and resumes from the same history as uninterrupted inference', async () => {
		const cache = new EncoderSilence();
		const reference = new Float32Array(59);
		const actual = reference.slice();
		let runs = 0;
		const encode = (state: Float32Array, sample: number) => {
			state.copyWithin(0, 1);
			state[state.length - 1] = sample;
			return Float32Array.of(state.reduce((sum, x) => sum + x));
		};
		for (const sample of [0.5, ...new Array<number>(90).fill(0), 0.001, 0, 0.75]) {
			const expected = encode(reference, sample);
			const mean = await cache.encode(Float32Array.of(sample), () => {
				runs++;
				return Promise.resolve(encode(actual, sample));
			});
			expect(mean).toEqual(expected);
			expect(actual).toEqual(reference);
		}
		expect(runs).toBe(1 + 59 + 3);
	});

	it('invalidates a settled history for negative zero, near-silence, or a reference reset', async () => {
		const cache = new EncoderSilence();
		let runs = 0;
		const encode = (value: number) =>
			cache.encode(Float32Array.of(value), () => Promise.resolve(Float32Array.of(++runs)));
		for (let i = 0; i < 65; i++) await encode(0);
		expect(runs).toBe(59);
		await encode(-0);
		expect(runs).toBe(60);
		for (let i = 0; i < 65; i++) await encode(0);
		await encode(Number.EPSILON);
		expect(runs).toBe(120);
		for (let i = 0; i < 65; i++) await encode(0);
		cache.reset();
		await encode(0);
		expect(runs).toBe(180);
	});
});
