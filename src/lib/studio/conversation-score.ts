import type { HaruTrace } from '../haru/trace';

export type ScoreSignal = 'outputRms' | 'inputRms' | 'hidden';

export interface StateChange {
	frame: number;
	percent: number;
	/** Index of the group with the largest absolute change in RMS. */
	group: number;
	before: number;
	after: number;
}

export interface ScoreHit {
	frame: number;
	time: number;
	signal: ScoreSignal;
	value: number | null;
	change: StateChange | null;
}

export interface Score {
	firstFrame: number;
	lastFrame: number;
	available: ScoreSignal[];
	rmsCeiling: number;
	frames: Map<number, HaruTrace>;
	changes: Map<number, StateChange>;
	peak: StateChange | null;
	voicePeak: StateChange | null;
	changeCeiling: number;
}

const FPS = 7.5;
const SAMPLE_INTERVAL = 3;
const GROUPS = 64;
const SIGNALS: ScoreSignal[] = ['outputRms', 'inputRms', 'hidden'];

function validLevel(value: number | null | undefined): value is number {
	return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

// Frames are immutable after publication. Keep only weak references as the live window rolls.
const summaries = new WeakMap<HaruTrace, { peak: number; voice: boolean; mic: boolean }>();
function audioSummary(row: HaruTrace) {
	let summary = summaries.get(row);
	if (summary) return summary;
	let peak = 0;
	function scan(bins: number[] | undefined, rms: number | null) {
		let present = false;
		for (const value of bins?.length ? bins : [rms]) {
			if (!validLevel(value)) continue;
			present = true;
			peak = Math.max(peak, value);
		}
		return present;
	}
	const voice = scan(row.outputEnvelope, row.outputRms);
	const mic = scan(row.inputEnvelope, row.inputRms);
	summary = { peak, voice, mic };
	summaries.set(row, summary);
	return summary;
}

/** Relative Euclidean distance between two consecutive profiles of 64 nonnegative group RMS values. */
function compareStates(previous: HaruTrace, current: HaruTrace): StateChange | null {
	const a = previous.hidden;
	const b = current.hidden;
	if (current.frame - previous.frame !== SAMPLE_INTERVAL || a?.length !== GROUPS || b?.length !== GROUPS) return null;
	let referencePower = 0;
	let differencePower = 0;
	let largest = -1;
	let group = 0;
	for (let i = 0; i < GROUPS; i++) {
		if (!validLevel(a[i]) || !validLevel(b[i])) return null;
		const delta = b[i] - a[i];
		referencePower += a[i] * a[i];
		differencePower += delta * delta;
		if (Math.abs(delta) > largest) {
			largest = Math.abs(delta);
			group = i;
		}
	}
	if (referencePower === 0) return null;
	return { frame: current.frame, percent: 100 * Math.sqrt(differencePower / referencePower), group, before: a[group], after: b[group] };
}

export function makeScore(history: readonly HaruTrace[]): Score {
	const frames = new Map<number, HaruTrace>();
	const changes = new Map<number, StateChange>();
	let peak: StateChange | null = null;
	let voicePeak: StateChange | null = null;
	let audioPeak = 0;
	let hasVoice = false;
	let hasMic = false;
	let hasHidden = false;
	let firstFrame = Infinity;
	let lastFrame = -Infinity;
	for (const row of history) frames.set(row.frame, row);
	for (const row of frames.values()) {
		firstFrame = Math.min(firstFrame, row.frame);
		lastFrame = Math.max(lastFrame, row.frame);
		const summary = audioSummary(row);
		audioPeak = Math.max(audioPeak, summary.peak);
		hasVoice ||= summary.voice;
		hasMic ||= summary.mic;
		if (row.hidden?.length !== GROUPS) continue;
		hasHidden = true;
		const previous = frames.get(row.frame - SAMPLE_INTERVAL);
		const change = previous && compareStates(previous, row);
		if (change) {
			changes.set(row.frame, change);
			if (!peak || change.percent > peak.percent) peak = change;
			if (row.outputRms > 0.002 && (!voicePeak || change.percent > voicePeak.percent)) voicePeak = change;
		}
	}
	const available: ScoreSignal[] = [];
	if (hasVoice) available.push('outputRms');
	if (hasMic) available.push('inputRms');
	if (hasHidden) available.push('hidden');
	return {
		firstFrame: frames.size ? firstFrame : 1,
		lastFrame: frames.size ? lastFrame : 0,
		frames, changes, peak, voicePeak, available,
		rmsCeiling: Math.max(0.3, Math.ceil(audioPeak * 20) / 20),
		changeCeiling: Math.max(25, Math.ceil((peak?.percent ?? 0) / 25) * 25)
	};
}

function frameCount(score: Score) {
	return Math.max(1, score.lastFrame - score.firstFrame + 1);
}

/** x=1 denotes the end of the final 133 ms cell. Fractional frame positions locate its interior. */
export function scoreX(score: Score, frame: number) {
	return Math.max(0, Math.min(1, (frame - score.firstFrame) / frameCount(score)));
}

export function scoreFrameAt(score: Score, fraction: number) {
	return Math.max(score.firstFrame, Math.min(score.lastFrame, score.firstFrame + Math.floor(fraction * frameCount(score) + 1e-9)));
}

export function scoreTicks(score: Score, width: number): { time: number; x: number }[] {
	if (!score.frames.size) return [];
	const duration = frameCount(score) / FPS;
	const desiredSpacing = duration / Math.max(2, width / (width < 600 ? 56 : 90));
	const steps = [0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 300, 600];
	const step = steps.find((spacing) => spacing >= desiredSpacing) ?? 3600;
	const start = (score.firstFrame - 1) / FPS;
	const end = start + duration;
	const ticks = [];
	for (let i = Math.ceil((start - 1e-8) / step); i * step <= end + 1e-8; i++) {
		const time = i === 0 ? 0 : i * step;
		ticks.push({ time, x: scoreX(score, 1 + time * FPS) });
	}
	return ticks;
}

export function scoreHit(score: Score, x: number, y: number, width: number, height: number): ScoreHit | null {
	if (!score.frames.size || width <= 0 || height <= 0 || x < 0 || x > width || y < 0 || y > height) return null;
	const fraction = x / width;
	const frame = scoreFrameAt(score, fraction);
	const sample = score.frames.get(frame);
	const signal = SIGNALS[Math.min(2, Math.floor(3 * y / height))];
	if (signal === 'hidden') {
		// A cursor between two readings shows the most recent completed comparison, with its actual timestamp.
		let change: StateChange | null = null;
		for (let offset = 0; offset < SAMPLE_INTERVAL && !change; offset++) {
			change = score.changes.get(frame - offset) ?? null;
		}
		const observedFrame = change?.frame ?? frame;
		return { frame: observedFrame, time: (observedFrame - 1) / FPS, signal, value: change?.percent ?? null, change };
	}
	const bins = signal === 'outputRms' ? sample?.outputEnvelope : sample?.inputEnvelope;
	let value = sample?.[signal];
	let sampleStart = frame - 1;
	if (bins?.length) {
		const subframe = Math.max(0, score.firstFrame + fraction * frameCount(score) - frame);
		const bin = Math.min(bins.length - 1, Math.floor(subframe * bins.length + 1e-9));
		sampleStart += bin / bins.length;
		value = bins[bin];
	}
	return { frame, time: sampleStart / FPS, signal, value: validLevel(value) ? value : null, change: null };
}

/** Keep the peak measured in each visible horizontal pixel. Inspection retains all original audio bins. */
function plotAudio(ctx: CanvasRenderingContext2D, score: Score, voice: boolean, width: number, height: number) {
	const center = (voice ? 0.5 : 1.5) * height;
	const gain = height * 0.44 / score.rmsCeiling;
	const frameWidth = width / frameCount(score);
	const xs: number[] = [];
	const ys: number[] = [];
	ctx.strokeStyle = voice ? '#efcd94' : '#91d4bf';
	ctx.fillStyle = voice ? 'rgba(234,202,147,.25)' : 'rgba(140,207,189,.25)';
	ctx.lineWidth = 1.05;
	ctx.lineJoin = 'round';
	let left = 0;
	let right = 0;
	let pixel = -1;
	function finish() {
		if (!xs.length) return;
		ctx.beginPath();
		ctx.moveTo(left, center - ys[0]);
		for (let i = 0; i < xs.length; i++) ctx.lineTo(xs[i], center - ys[i]);
		ctx.lineTo(right, center - ys[ys.length - 1]);
		ctx.lineTo(right, center + ys[ys.length - 1]);
		for (let i = xs.length - 1; i >= 0; i--) ctx.lineTo(xs[i], center + ys[i]);
		ctx.lineTo(left, center + ys[0]);
		ctx.closePath();
		ctx.fill();
		ctx.stroke();
		xs.length = ys.length = 0;
		pixel = -1;
	}
	let previous = score.firstFrame - 1;
	for (const row of score.frames.values()) {
		if (row.frame !== previous + 1) finish();
		previous = row.frame;
		const bins = voice ? row.outputEnvelope : row.inputEnvelope;
		const count = bins?.length || 1;
		const cell = frameWidth / count;
		const start = (row.frame - score.firstFrame) * frameWidth;
		for (let i = 0; i < count; i++) {
			const value = bins?.length ? bins[i] : (voice ? row.outputRms : row.inputRms);
			if (!validLevel(value)) {
				finish();
				continue;
			}
			const x = start + (i + 0.5) * cell;
			const nextPixel = Math.floor(x);
			if (!xs.length) left = start + i * cell;
			right = start + (i + 1) * cell;
			if (nextPixel === pixel) {
				const index = ys.length - 1;
				if (value * gain > ys[index]) {
					xs[index] = x;
					ys[index] = value * gain;
				}
			} else {
				pixel = nextPixel;
				xs.push(x);
				ys.push(value * gain);
			}
		}
	}
	finish();
}

function plotChanges(ctx: CanvasRenderingContext2D, score: Score, width: number, laneHeight: number) {
	const floor = laneHeight * 2.87;
	const range = laneHeight * 0.69;
	const yAt = (change: StateChange) => floor - range * change.percent / score.changeCeiling;
	ctx.strokeStyle = 'rgba(177,163,213,.18)';
	ctx.beginPath();
	ctx.moveTo(0, floor);
	ctx.lineTo(width, floor);
	ctx.stroke();
	const gradient = ctx.createLinearGradient(0, floor - range, 0, floor);
	gradient.addColorStop(0, 'rgba(192,174,227,.35)');
	gradient.addColorStop(1, 'rgba(135,113,184,.045)');
	const line = new Path2D();
	const area = new Path2D();
	const points = new Path2D();
	let last = -Infinity;
	let lastX = 0;
	for (const change of score.changes.values()) {
		const x = width * scoreX(score, change.frame);
		const y = yAt(change);
		if (change.frame !== last + SAMPLE_INTERVAL) {
			if (Number.isFinite(last)) {
				area.lineTo(lastX, floor);
				area.closePath();
			}
			area.moveTo(x, floor);
			area.lineTo(x, y);
			line.moveTo(x, y);
		} else {
			line.lineTo(x, y);
			area.lineTo(x, y);
		}
		points.moveTo(x + 1.6, y);
		points.arc(x, y, 1.6, 0, 2 * Math.PI);
		last = change.frame;
		lastX = x;
	}
	if (!Number.isFinite(last)) return;
	area.lineTo(lastX, floor);
	area.closePath();
	ctx.fillStyle = gradient;
	ctx.fill(area);
	ctx.strokeStyle = '#baaad7';
	ctx.lineWidth = 1.4;
	ctx.stroke(line);
	ctx.fillStyle = '#d4c6e9';
	ctx.fill(points);
	if (score.peak) {
		ctx.beginPath();
		ctx.arc(width * scoreX(score, score.peak.frame), yAt(score.peak), 3.4, 0, 2 * Math.PI);
		ctx.fillStyle = '#17171e';
		ctx.fill();
		ctx.stroke();
	}
}

const previousPaints = new WeakMap<HTMLCanvasElement, { score: Score; width: number; height: number; dpr: number }>();

export function paintScore(canvas: HTMLCanvasElement, score: Score) {
	const width = canvas.clientWidth;
	const height = canvas.clientHeight;
	if (!width || !height) return;
	const dpr = Math.min(1.5, window.devicePixelRatio || 1);
	const previous = previousPaints.get(canvas);
	if (previous?.score === score && previous.width === width && previous.height === height && previous.dpr === dpr) return;
	const w = Math.round(width * dpr);
	const h = Math.round(height * dpr);
	if (canvas.width !== w) canvas.width = w;
	if (canvas.height !== h) canvas.height = h;
	const ctx = canvas.getContext('2d');
	if (!ctx) return;
	previousPaints.set(canvas, { score, width, height, dpr });
	canvas.dataset.streams = score.available.join(',');
	ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
	ctx.clearRect(0, 0, width, height);
	const laneHeight = height / 3;
	ctx.strokeStyle = 'rgba(157, 179, 182, .09)';
	ctx.lineWidth = 1;
	ctx.beginPath();
	for (const { x } of scoreTicks(score, width)) {
		ctx.moveTo(Math.round(x * width) + 0.5, 0);
		ctx.lineTo(Math.round(x * width) + 0.5, height);
	}
	for (let lane = 0; lane < 2; lane++) {
		const base = (lane + 0.5) * laneHeight;
		ctx.moveTo(0, base);
		ctx.lineTo(width, base);
	}
	ctx.stroke();
	plotAudio(ctx, score, true, width, laneHeight);
	plotAudio(ctx, score, false, width, laneHeight);
	plotChanges(ctx, score, width, laneHeight);
}
