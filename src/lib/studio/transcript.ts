import { EOP, EOS, PAD } from '#lib/haru/sampling.ts';

export interface TranscriptLine {
	first: number;
	last: number;
	text: string;
}

export function transcriptTime(frame: number) {
	const tenths = Math.round(Math.max(0, frame - 1) * 10 / 7.5);
	const minutes = Math.floor(tenths / 600);
	const seconds = String(Math.floor(tenths / 10) % 60).padStart(2, '0');
	return `${minutes}:${seconds}.${tenths % 10}`;
}

const sentenceEnd = /[.!?。！？][”’"'»）)]*$/u;
const startsWithPunctuation = /^[\p{P}\p{M}]/u;
const unspacedScript = /^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]/u;

/** Keeps text independently of the much shorter audio/activation inspection window. */
export class Transcript {
	readonly lines: TranscriptLine[] = [];
	private boundary = false;
	private space = false;
	private pendingOnset: number | null = null;

	append(frame: number, tokenId: number, delta: string) {
		if (tokenId === PAD || tokenId === EOP || tokenId === EOS) {
			this.boundary ||= tokenId === EOP || tokenId === EOS;
			this.space ||= !!delta;
			return false;
		}
		if (!delta) {
			// A UTF-8 character may need multiple model tokens to decode.
			this.pendingOnset ??= frame;
			return false;
		}
		if (!delta.trim()) {
			this.space = true;
			this.boundary ||= delta.includes('\n');
			return false;
		}

		const onset = this.pendingOnset ?? frame;
		const previous = this.lines.at(-1);
		const word = delta.trimStart();
		const wordStart = this.space || word !== delta || unspacedScript.test(word);
		const lengthBreak = previous && ((previous.text.length >= 144 && wordStart) || previous.text.length >= 240);
		const sentenceBreak = previous && wordStart && sentenceEnd.test(previous.text) && !startsWithPunctuation.test(word);
		const startsLine = !previous || this.boundary || onset - previous.last > 4 || sentenceBreak || lengthBreak;
		if (startsLine) {
			this.lines.push({ first: onset, last: frame, text: word });
		} else {
			const needsSpace = this.space && !/^\s/u.test(delta) && !startsWithPunctuation.test(word);
			this.lines[this.lines.length - 1] = {
				first: previous.first,
				last: frame,
				text: previous.text + (needsSpace ? ' ' : '') + delta
			};
		}
		this.boundary = false;
		this.space = false;
		this.pendingOnset = null;
		return true;
	}

	/** A phrase aligned with a sampled model state, with a two-frame allowance at the end. */
	near(frame: number) {
		let left = 0, right = this.lines.length;
		while (left < right) {
			const middle = Math.floor((left + right) / 2);
			if (this.lines[middle].first <= frame) left = middle + 1;
			else right = middle;
		}
		const line = this.lines[left - 1];
		return line && frame <= line.last + 2 ? line : undefined;
	}

	toText() {
		return this.lines.map((line) => `[${transcriptTime(line.first)}] ${line.text.trimEnd()}`).join('\n');
	}
}
