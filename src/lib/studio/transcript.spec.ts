import { describe, expect, it } from 'vitest';
import { EOP, PAD } from '#lib/haru/sampling.ts';
import { Transcript, transcriptTime } from './transcript';

describe('timestamped transcript', () => {
	it('preserves token fragments, short pauses, sentence breaks and speech onsets', () => {
		const log = new Transcript();
		log.append(44, 1, 'Hi');
		log.append(45, 2, ',');
		log.append(46, PAD, ' ');
		log.append(47, 3, 'Har');
		log.append(48, 4, 'u.');
		log.append(49, 5, ' Can');
		log.append(50, 6, ' you');
		log.append(51, EOP, ' ');
		log.append(120, 7, ' hear?');
		expect(log.near(43)).toBeUndefined();
		expect(log.near(48)?.first).toBe(44);
		expect(log.near(49)?.first).toBe(49);
		expect(log.near(52)?.first).toBe(49);
		expect(log.near(53)).toBeUndefined();
		expect(log.toText()).toBe('[0:05.7] Hi, Haru.\n[0:06.4] Can you\n[0:15.9] hear?');
	});

	it('attributes characters to the first token needed to decode them and retains old onsets', () => {
		const log = new Transcript();
		log.append(151, 1, '');
		log.append(152, 2, 'あ');
		log.append(153, 3, '。');
		log.append(154, 4, '聞');
		log.append(155, 5, 'く');
		log.append(18001, 6, 'Hello');
		expect(log.lines.map((line) => [line.first, line.text])).toEqual([[151, 'あ。'], [154, '聞く'], [18001, 'Hello']]);
		expect(transcriptTime(18001)).toBe('40:00.0');
	});

	it('keeps decimal token fragments in the same phrase', () => {
		const log = new Transcript();
		for (const [index, token] of ['It', ' is', ' 3', '.', '2', ' meters', '.', ' Good', '.'].entries()) {
			log.append(index + 1, 1, token);
		}
		expect(log.lines.map((line) => line.text)).toEqual(['It is 3.2 meters.', 'Good.']);
	});

	it('caps uninterrupted passages and keeps finalized lines stable as tokens arrive', () => {
		const log = new Transcript();
		for (let i = 1; i <= 27_000; i++) log.append(i, 1, ' word');
		const first = log.lines[0];
		log.append(27_001, 2, '.');
		expect(log.lines.length).toBeGreaterThan(900);
		expect(log.lines[0]).toBe(first);
		expect(log.lines.every((line) => line.text.length < 160)).toBe(true);
	});
});
