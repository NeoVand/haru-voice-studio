import type { HaruTrace } from '../haru/trace';

export type ScoreSignal = 'outputRms' | 'inputRms' | 'hidden';

export interface ScoreHit {
	frame: number;
	time: number;
	signal: ScoreSignal;
	group: number | null;
	value: number | null;
}

interface Envelope {
	/** Center of each measured audio interval, in model-frame coordinates. */
	centers: number[];
	levels: number[];
	widths: number[];
}

export interface Score {
	firstFrame: number;
	lastFrame: number;
	available: ScoreSignal[];
	rmsCeiling: number;
	frames: Map<number, HaruTrace>;
	voice: Envelope;
	microphone: Envelope;
	hidden: HaruTrace[];
}

const FPS = 7.5;
const GROUPS = 64;
const HEAT_INSET = 0.12;
const SIGNALS: ScoreSignal[] = ['outputRms', 'inputRms', 'hidden'];

function validLevel(value: number | null | undefined): value is number {
	return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function addAudioFrame(
	envelope: Envelope,
	frame: number,
	bins: number[] | undefined,
	rms: number | null
) {
	const values = bins?.length ? bins : [rms];
	const cell = 1 / values.length;
	for (let i = 0; i < values.length; i++) {
		const value = values[i];
		if (!validLevel(value)) continue;
		envelope.centers.push(frame + (i + 0.5) * cell);
		envelope.levels.push(value);
		envelope.widths.push(cell);
	}
}

/** Collect per-interval PCM RMS. Older traces supply one measurement per model frame. */
export function makeScore(history: readonly HaruTrace[]): Score {
	const frames = new Map<number, HaruTrace>();
	for (const sample of history) frames.set(sample.frame, sample);
	const voice: Envelope = { centers: [], levels: [], widths: [] };
	const microphone: Envelope = { centers: [], levels: [], widths: [] };
	const hidden: HaruTrace[] = [];
	let firstFrame = Infinity;
	let lastFrame = -Infinity;
	// Haru emits frames in chronological order. A missing frame never receives a synthetic level.
	for (const sample of frames.values()) {
		firstFrame = Math.min(firstFrame, sample.frame);
		lastFrame = Math.max(lastFrame, sample.frame);
		addAudioFrame(voice, sample.frame, sample.outputEnvelope, sample.outputRms);
		addAudioFrame(microphone, sample.frame, sample.inputEnvelope, sample.inputRms);
		if (sample.hidden?.length === GROUPS) hidden.push(sample);
	}
	// Both audio lanes share one linear RMS scale. A quiet window keeps headroom for normal speech.
	const peak = Math.max(
		voice.levels.reduce((a, b) => Math.max(a, b), 0),
		microphone.levels.reduce((a, b) => Math.max(a, b), 0)
	);
	const rmsCeiling = Math.max(0.3, Math.ceil(peak * 20) / 20);
	const available: ScoreSignal[] = [];
	if (voice.centers.length) available.push('outputRms');
	if (microphone.centers.length) available.push('inputRms');
	if (hidden.length) available.push('hidden');
	return {
		firstFrame: frames.size ? firstFrame : 1,
		lastFrame: frames.size ? lastFrame : 0,
		frames,
		rmsCeiling,
		voice,
		microphone,
		hidden,
		available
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
	return Math.max(
		score.firstFrame,
		Math.min(score.lastFrame, score.firstFrame + Math.floor(fraction * frameCount(score) + 1e-9))
	);
}

export function scoreTicks(score: Score, width: number): { time: number; x: number }[] {
	if (!score.frames.size) return [];
	const duration = frameCount(score) / FPS;
	const labelSpacing = width < 600 ? 56 : 90;
	const desiredSpacing = duration / Math.max(2, width / labelSpacing);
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

/** Vertical center of a hidden-state group in the three-lane plot, as a fraction. */
export function scoreGroupY(group: number) {
	const center = (Math.max(0, Math.min(GROUPS - 1, group)) + 0.5) / GROUPS;
	return (2 + HEAT_INSET + (1 - 2 * HEAT_INSET) * center) / 3;
}

export function scoreHit(
	score: Score,
	x: number,
	y: number,
	width: number,
	height: number
): ScoreHit | null {
	if (!score.frames.size || width <= 0 || height <= 0 || x < 0 || x > width || y < 0 || y > height)
		return null;
	const fraction = x / width;
	const frame = scoreFrameAt(score, fraction);
	const sample = score.frames.get(frame);
	const lanePosition = (3 * y) / height;
	const lane = Math.min(2, Math.floor(lanePosition));
	const signal = SIGNALS[lane];
	let group: number | null = null;
	let value: number | null | undefined;
	let sampleStart = frame - 1;
	if (signal === 'hidden') {
		const relative = (lanePosition - lane - HEAT_INSET) / (1 - 2 * HEAT_INSET);
		group = Math.min(GROUPS - 1, Math.max(0, Math.floor(relative * GROUPS)));
		value = sample?.hidden?.[group];
	} else {
		const bins = signal === 'outputRms' ? sample?.outputEnvelope : sample?.inputEnvelope;
		if (bins?.length) {
			const subframe = Math.max(0, score.firstFrame + fraction * frameCount(score) - frame);
			const bin = Math.min(bins.length - 1, Math.floor(subframe * bins.length + 1e-9));
			sampleStart += bin / bins.length;
			value = bins[bin];
		} else {
			value = sample?.[signal];
		}
	}
	return { frame, time: sampleStart / FPS, signal, group, value: validLevel(value) ? value : null };
}

const styles = {
	voice: { rgb: '234, 202, 147', edge: '#efcd94' },
	microphone: { rgb: '140, 207, 189', edge: '#91d4bf' }
};

/** The pair of bounds shows ±RMS about the centerline. Each knot is a measured interval. */
function plotEnvelope(
	ctx: CanvasRenderingContext2D,
	score: Score,
	envelope: Envelope,
	width: number,
	top: number,
	laneHeight: number,
	style: typeof styles.voice
) {
	const center = top + laneHeight * 0.5;
	const radius = laneHeight * 0.44;
	const frameWidth = width / frameCount(score);
	const { centers, levels, widths } = envelope;
	const xAt = (index: number) => ((centers[index] - score.firstFrame) * width) / frameCount(score);
	const extent = (index: number) => (radius * levels[index]) / score.rmsCeiling;
	const fill = ctx.createLinearGradient(0, center - radius, 0, center + radius);
	fill.addColorStop(0, 'rgba(' + style.rgb + ',.09)');
	fill.addColorStop(0.5, 'rgba(' + style.rgb + ',.40)');
	fill.addColorStop(1, 'rgba(' + style.rgb + ',.09)');
	ctx.fillStyle = fill;
	ctx.lineWidth = 1.05;
	ctx.strokeStyle = style.edge;
	ctx.lineJoin = 'round';

	let start = 0;
	while (start < centers.length) {
		let end = start;
		while (
			end + 1 < centers.length &&
			centers[end + 1] - centers[end] <= (widths[end] + widths[end + 1]) * 0.5 + 1e-8
		)
			end++;
		const left = xAt(start) - frameWidth * widths[start] * 0.5;
		const right = xAt(end) + frameWidth * widths[end] * 0.5;
		const bounds = new Path2D();
		bounds.moveTo(left, center - extent(start));
		bounds.lineTo(xAt(start), center - extent(start));
		// Interpolate between adjacent RMS bins without overshoot or invented carrier oscillations.
		function edge(from: number, to: number, direction: number) {
			for (let i = from; i !== to; i += direction) {
				const next = i + direction;
				const x0 = xAt(i);
				const x1 = xAt(next);
				const handle = (x1 - x0) * 0.3;
				const y0 = center - direction * extent(i);
				const y1 = center - direction * extent(next);
				if (Math.abs(x1 - x0) < 1) bounds.lineTo(x1, y1);
				else bounds.bezierCurveTo(x0 + handle, y0, x1 - handle, y1, x1, y1);
			}
		}
		edge(start, end, 1);
		bounds.lineTo(right, center - extent(end));
		bounds.lineTo(right, center + extent(end));
		bounds.lineTo(xAt(end), center + extent(end));
		edge(end, start, -1);
		bounds.lineTo(left, center + extent(start));
		bounds.closePath();
		ctx.fill(bounds);
		ctx.stroke(bounds);
		start = end + 1;
	}
}

// Color stops are absolute group RMS values. A given magnitude keeps the same color across a session.
const HEAT_STOPS = [
	[0, 28, 34, 51],
	[1.6, 44, 49, 76],
	[2.2, 62, 65, 94],
	[2.7, 86, 77, 118],
	[3.1, 117, 96, 145],
	[3.7, 158, 125, 166],
	[4.4, 193, 158, 182],
	[6, 220, 195, 203],
	[10, 233, 216, 211],
	[16, 245, 232, 222]
];
const heatPalette = new Uint8Array(257 * 3);
for (let i = 0; i <= 256; i++) {
	const rms = i / 16;
	const upper = HEAT_STOPS.findIndex((stop) => stop[0] >= rms);
	const b = HEAT_STOPS[upper];
	const a = HEAT_STOPS[Math.max(upper - 1, 0)];
	const t = (rms - a[0]) / Math.max(0.001, b[0] - a[0]);
	for (let c = 0; c < 3; c++) heatPalette[3 * i + c] = Math.round(a[c + 1] + (b[c + 1] - a[c + 1]) * t);
}

const heatAtlases = new WeakMap<Score, HTMLCanvasElement>();

function heatAtlas(score: Score) {
	const cached = heatAtlases.get(score);
	if (cached) return cached;
	const atlas = document.createElement('canvas');
	atlas.width = score.hidden.length;
	atlas.height = GROUPS;
	const ctx = atlas.getContext('2d');
	if (!ctx) return atlas;
	const image = ctx.createImageData(atlas.width, GROUPS);
	for (let i = 0; i < score.hidden.length; i++) {
		const groups = score.hidden[i].hidden!;
		for (let g = 0; g < GROUPS; g++) {
			if (!validLevel(groups[g])) continue;
			const color = 3 * Math.min(256, Math.round(16 * groups[g]));
			const pixel = 4 * (g * atlas.width + i);
			image.data[pixel] = heatPalette[color];
			image.data[pixel + 1] = heatPalette[color + 1];
			image.data[pixel + 2] = heatPalette[color + 2];
			image.data[pixel + 3] = 255;
		}
	}
	ctx.putImageData(image, 0, 0);
	heatAtlases.set(score, atlas);
	return atlas;
}

const previousPaints = new WeakMap<
	HTMLCanvasElement,
	{ score: Score; width: number; height: number; dpr: number }
>();

export function paintScore(canvas: HTMLCanvasElement, score: Score) {
	const width = canvas.clientWidth;
	const height = canvas.clientHeight;
	if (!width || !height) return;
	const dpr = Math.min(1.5, window.devicePixelRatio || 1);
	const previous = previousPaints.get(canvas);
	if (
		previous?.score === score &&
		previous.width === width &&
		previous.height === height &&
		previous.dpr === dpr
	)
		return;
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
	plotEnvelope(ctx, score, score.voice, width, 0, laneHeight, styles.voice);
	plotEnvelope(ctx, score, score.microphone, width, laneHeight, laneHeight, styles.microphone);
	if (score.hidden.length) {
		// One thin column spans the actual sampled frame only. Unsampled frames remain clear.
		const top = (2 + HEAT_INSET) * laneHeight;
		const band = laneHeight * (1 - 2 * HEAT_INSET);
		const atlas = heatAtlas(score);
		const cellWidth = width / frameCount(score);
		ctx.imageSmoothingEnabled = false;
		for (let i = 0; i < score.hidden.length; i++) {
			const x = (score.hidden[i].frame - score.firstFrame) * cellWidth;
			ctx.drawImage(atlas, i, 0, 1, GROUPS, x, top, cellWidth, band);
		}
	}
}
