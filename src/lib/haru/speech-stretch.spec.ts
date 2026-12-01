import { describe, expect, it } from 'vitest';
import { extendSpeechBlock } from './speech-stretch';

const length = 3200;
const rate = 24_000;
const sineAt = (i: number) => 0.4 * Math.sin(2 * Math.PI * i * 200 / rate);

describe('pitch-preserving PCM extension', () => {
	it('finds whole pitch periods near the requested length and leaves both joins smooth', () => {
		const input = Float32Array.from({ length }, (_, i) => sineAt(i));
		const output = extendSpeechBlock(input, 450);
		expect(output.length - length).toBe(480);
		let maxError = 0;
		for (let i = 0; i < output.length; i++) maxError = Math.max(maxError, Math.abs(output[i] - sineAt(i)));
		expect(maxError).toBeLessThan(1e-6);
		expect(output.slice(0, 384)).toEqual(input.slice(0, 384));
		expect(output.slice(-384)).toEqual(input.slice(-384));
	});

	it('bounds expansion under tiny and oversized requests and preserves silent PCM', () => {
		const input = new Float32Array(length);
		expect(extendSpeechBlock(input, 1)).toEqual(new Float32Array(3328));
		expect(extendSpeechBlock(input, 20_000)).toEqual(new Float32Array(3776));
	});

	it('keeps isolated transients intact when extending a quiet span', () => {
		const input = new Float32Array(length);
		// The first proposed repeat would copy this impulse between two silent overlap windows.
		input[805] = -0.6;
		input[1250] = 0.8;
		input[2075] = -0.95;
		const output = extendSpeechBlock(input, 400);
		expect(output.length).toBe(length + 400);
		expect(output.filter(value => value !== 0)).toEqual(input.filter(value => value !== 0));
	});

	it('can extend low-level room noise without injecting a louder sample', () => {
		const input = Float32Array.from({ length }, (_, i) => ((i % 17) - 8) * 0.0001);
		const output = extendSpeechBlock(input, 450);
		expect(output.length).toBe(length + 450);
		expect(output.every(value => Number.isFinite(value) && Math.abs(value) <= 0.00081)).toBe(true);
	});

	it('returns the same input for no deficit, unusable PCM, or very short input', () => {
		const input = Float32Array.from({ length }, (_, i) => sineAt(i));
		for (const request of [0, -10, NaN, Infinity]) expect(extendSpeechBlock(input, request)).toBe(input);
		const short = input.subarray(0, 8);
		expect(extendSpeechBlock(short, 30)).toBe(short);
		input[10] = NaN;
		expect(extendSpeechBlock(input, 400)).toBe(input);
	});

	it('leaves loud, uncorrelated noise alone if it cannot find a safe splice', () => {
		let seed = 42;
		const noise = Float32Array.from({ length }, () => {
			seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
			return (seed / 2 ** 32 - 0.5) * 0.5;
		});
		expect(extendSpeechBlock(noise, 450)).toBe(noise);
	});
});
