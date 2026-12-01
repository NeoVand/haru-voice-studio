import { describe, expect, it } from 'vitest';
import { Sampler } from './sampling';
import { defaultSettings } from './settings';

describe('sampling Haru’s full vocabulary', () => {
	// Reference selections from the stable descending softmax sampler. Keep ties in token order.
	it.each([
		{ topK: 25, tied: false, expected: [96655, 231408, 168501, 216629] },
		{ topK: 129, tied: false, expected: [198659, 40509, 205606, 18204] },
		{ topK: 0, tied: false, expected: [201196, 104400, 213419, 85670] },
		{ topK: 129, tied: true, expected: [68716, 16221, 42413, 18769] },
		{ topK: 0, tied: true, expected: [235506, 176887, 66131, 214334] }
	])('retains seeded choices for top-k $topK with ties $tied', ({ topK, tied, expected }) => {
		let state = 355;
		const scores = Float32Array.from({ length: 248320 }, () => {
			state = (Math.imul(1664525, state) + 1013904223) >>> 0;
			const value = Math.fround((state / 4294967296) ** 5 * 35 - 28);
			return tied ? Math.floor(4 * value) / 4 : value;
		});
		if (tied) scores[7] = -0;
		const sampler = new Sampler({
			...defaultSettings(), topK, seed: 123, topP: 0.93, temperature: 0.9,
			dryEnabled: false, eopBias: 0
		});
		const stream = Float32Array.of(4, 2);
		const tokens = expected.map((_, index) => sampler.token(scores.slice(), stream, index === 0));
		expect(tokens).toEqual(expected);
	});
});
