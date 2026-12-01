import { describe, expect, it } from 'vitest';
import { PlayoutClock } from './playout';

const duration = 3200 / 24000;

describe('speech playout', () => {
	it('keeps jittery frames contiguous at their original rate', () => {
		const clock = new PlayoutClock();
		let arrival = 0;
		let end = clock.schedule(arrival, duration, 0.1).start + duration;
		for (const delay of [0.16, 0.116, 0.184, 0.092, 0.14, 0.155, 0.104]) {
			arrival += delay;
			const frame = clock.schedule(arrival, duration, 0.1);
			expect(frame.start).toBeCloseTo(end, 8);
			expect(frame.health.gaps).toBe(0);
			end = frame.start + duration;
		}
	});

	it('builds a reserve during silence when GPU production is slower than speech', () => {
		const clock = new PlayoutClock();
		let time = 0;
		let end = 0;
		for (let i = 0; i < 28; i++) {
			time += 0.195;
			end = clock.schedule(time, duration, 0.0002).start + duration;
		}
		for (let i = 0; i < 12; i++) {
			time += 0.195;
			const frame = clock.schedule(time, duration, 0.1);
			if (i > 0) expect(frame.start).toBeCloseTo(end, 8);
			else expect(frame.start - time).toBeLessThanOrEqual(1.25);
			expect(frame.health.gaps).toBe(0);
			end = frame.start + duration;
		}
	});

	it('does not mistake first-use GPU compilation for steady-state playback latency', () => {
		const clock = new PlayoutClock();
		clock.schedule(0, duration, 0);
		clock.schedule(1.8, duration, 0.0012);
		const firstWord = clock.schedule(3.8, duration, 0.1);
		expect(firstWord.start - 3.8).toBeLessThan(0.25);
		for (let n = 1; n <= 20; n++) {
			const now = 3.8 + n * duration;
			const block = clock.schedule(now, duration, 0.12);
			expect(block.start - now).toBeLessThan(0.25);
			expect(block.health.gaps).toBe(0);
		}
	});

	it('resumes an interrupted word promptly without imposing a second rebuffer delay', () => {
		const clock = new PlayoutClock();
		clock.schedule(0, duration, 0.15);
		const recovery = clock.schedule(0.56, duration, 0.1);
		expect(recovery.health.gaps).toBe(1);
		expect(recovery.start - 0.56).toBeLessThan(0.02);
		expect(recovery.health.lastGapMs).toBeCloseTo(222, 0);
		const following = clock.schedule(0.72, duration, 0.2);
		expect(following.start - 0.72).toBeLessThan(0.02);
	});

	it('keeps a long voiced passage contiguous when the GPU steadily produces 149 ms frames', () => {
		const clock = new PlayoutClock();
		let end = 0;
		let extended = 0;
		for (let i = 0; i < 140; i++) {
			let extension = 0;
			const frame = clock.schedule(i * 0.149, duration, 0.12, seconds => {
				extended++;
				extension = Math.round(seconds * 24_000) / 24_000;
				return extension;
			});
			if (i) expect(frame.start).toBeCloseTo(end, 8);
			expect(frame.health.gaps).toBe(0);
			end = frame.start + duration + extension;
		}
		expect(extended).toBeGreaterThan(100);
	});

	it('leaves speech unmodified at real-time speed', () => {
		const clock = new PlayoutClock();
		for (let i = 0; i < 100; i++) {
			const frame = clock.schedule(i * duration, duration, 0.12, () => {
				throw new Error('Unexpected time scaling at native speed.');
			});
			expect(frame.health.gaps).toBe(0);
		}
	});
});
