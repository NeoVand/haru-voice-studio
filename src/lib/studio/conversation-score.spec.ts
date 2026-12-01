import { describe, expect, it } from 'vitest';
import type { HaruTrace } from '../haru/trace';
import { makeScore, scoreHit, scoreX } from './conversation-score';

function frame(id: number, hidden: number[] | null, outputRms = 0): HaruTrace {
	return { frame: id, hidden, outputRms, inputRms: 0, inputLatent: null, outputLatent: [], token: '', tokenId: 0, stepMs: null };
}

const uniform = (level: number) => Array<number>(64).fill(level);

describe('hidden-state changes', () => {
	it('compares 64 group strengths to their previous norm and identifies the largest contribution', () => {
		const next = uniform(2);
		next[11] = 6;
		const score = makeScore([frame(1, uniform(2)), frame(4, next, 0.3), frame(5, null), frame(6, null)]);
		expect(score.peak).toEqual({ frame: 4, percent: 25, group: 11, before: 2, after: 6 });
		expect(score.voicePeak).toBe(score.peak);
		const cursor = scoreHit(score, scoreX(score, 6), 5 / 6, 1, 1);
		expect(cursor).toMatchObject({ frame: 4, time: 0.4, value: 25 });
	});

	it('keeps quiet model activity and distinguishes a stable profile from a missing comparison', () => {
		const score = makeScore([
			frame(1, uniform(1)), frame(4, uniform(2)), frame(7, uniform(2)),
			frame(10, null), frame(13, uniform(1)), frame(16, uniform(1))
		]);
		expect(score.peak?.percent).toBe(100);
		expect(score.voicePeak).toBeNull();
		expect(score.changes.get(7)?.percent).toBe(0);
		expect(score.changes.get(13)).toBeUndefined();
		expect(scoreHit(score, scoreX(score, 13), 0.85, 1, 1)?.value).toBeNull();
		expect(score.changes.get(16)?.percent).toBe(0);
	});

	it('omits percentages with an unavailable denominator or incomplete measurement', () => {
		const invalid = uniform(1);
		invalid[22] = NaN;
		const score = makeScore([frame(1, uniform(0)), frame(4, uniform(1)), frame(7, invalid), frame(10, uniform(1))]);
		expect(score.changes.size).toBe(0);
		expect(score.peak).toBeNull();
	});

	it('retains measured subframe audio values when rasterization reduces detail', () => {
		const sample = { ...frame(1, null), inputRms: null, outputEnvelope: [0, 0.6, 0.1, 0] };
		const score = makeScore([sample]);
		const voice = scoreHit(score, 0.3, 0.16, 1, 1);
		expect(voice?.value).toBe(0.6);
		expect(voice?.time).toBeCloseTo(1 / 30);
		expect(scoreHit(score, 0.3, 0.5, 1, 1)?.value).toBeNull();
	});
});
