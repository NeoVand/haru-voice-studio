import type { HaruTrace } from '../haru/trace';
import type { FilamentRenderer } from './filament-renderer';

export type FieldStream = 'outputLatent' | 'inputLatent' | 'hidden';
export interface FieldRow {
	frame: number;
	values: number[];
	height: Float32Array;
}
export type FieldLayers = Record<FieldStream, FieldRow[]>;

export interface FieldPoint {
	x: number;
	y: number;
	channel: number;
	row: number;
}

const CHANNELS = 64;
const MAX_DPR = 1.75;

/** Smooth local RMS across nearby channels and frames. Preserve raw values for inspection. */
export function fieldRows(history: HaruTrace[], stream: FieldStream, maxRows = 96): FieldRow[] {
	const rows: FieldRow[] = [];
	const energy: Float32Array[] = [];
	for (const sample of history.slice(-maxRows)) {
		const values = sample[stream];
		if (values?.length !== CHANNELS) continue;
		const filtered = new Float32Array(CHANNELS);
		for (let c = 0; c < CHANNELS; c++) {
			for (let d = -6; d <= 6; d++) {
				const value = values[Math.max(0, Math.min(CHANNELS - 1, c + d))];
				filtered[c] += (value * value * (7 - Math.abs(d))) / 49;
			}
		}
		rows.push({ frame: sample.frame, values, height: new Float32Array(CHANNELS) });
		energy.push(filtered);
	}
	if (!rows.length) return rows;
	const heights = new Float32Array(CHANNELS * rows.length);
	for (let r = 0; r < rows.length; r++) {
		for (let c = 0; c < CHANNELS; c++) {
			let local = 0;
			for (let d = -11; d <= 11; d++)
				local += (energy[Math.max(0, Math.min(rows.length - 1, r + d))][c] * (12 - Math.abs(d))) / 144;
			const rms = Math.sqrt(local);
			rows[r].height[c] = rms;
			heights[r * CHANNELS + c] = rms;
		}
	}
	heights.sort();
	const lo = heights[Math.floor(0.04 * (heights.length - 1))];
	const hi = heights[Math.ceil(0.99 * (heights.length - 1))];
	const range = Math.max(1e-6, hi - lo);
	for (const row of rows) {
		for (let c = 0; c < CHANNELS; c++)
			row.height[c] = Math.max(0, 1.25 * Math.tanh((row.height[c] - lo) / range));
	}
	return rows;
}

export function allFieldRows(history: HaruTrace[], maxRows = 96): FieldLayers {
	return {
		outputLatent: fieldRows(history, 'outputLatent', maxRows),
		inputLatent: fieldRows(history, 'inputLatent', maxRows),
		hidden: fieldRows(history, 'hidden', maxRows)
	};
}

export function hitField(surface: FieldPoint[][], x: number, y: number): FieldPoint | null {
	let best: FieldPoint | null = null;
	let distance = 30 ** 2;
	for (const ridge of surface) {
		for (const point of ridge) {
			const d = (point.x - x) ** 2 + (point.y - y) ** 2;
			if (d <= distance) {
				best = point;
				distance = d;
			}
		}
	}
	return best;
}

const STREAMS = ['outputLatent', 'inputLatent', 'hidden'] as const;
const DEPTH_BINS = 12;
const STRIDE = 9;

interface LayerGeometry {
	surface: FieldPoint[][];
	segments: Float32Array;
	bins: Uint8Array;
	counts: Int32Array;
}

interface Sculpture {
	layers: FieldLayers;
	width: number;
	height: number;
	dpr: number;
	firstFrame: number;
	lastFrame: number;
	surfaces: Record<FieldStream, FieldPoint[][]>;
	stamps: Float32Array;
	rasters: Partial<Record<FieldStream, HTMLCanvasElement>>;
}

const sculptures = new WeakMap<HTMLCanvasElement, Sculpture>();
const FRAMES_PER_SECOND = 7.5;

// A fixed per-fiber seed preserves its thickness and luster while the playhead moves.
function grain(index: number) {
	let x = Math.imul(index ^ (index >>> 16), 0x45d9f3b);
	x = Math.imul(x ^ (x >>> 16), 0x45d9f3b);
	return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
}

// A cubic B-spline through each set of fractional (x, y, depth) coordinates defines a
// neutral path. The measured vectors independently steer the width, curvature, and twist.
// prettier-ignore
const GUIDES = {
	outputLatent: [
		[0.039, 0.75, 0.18], [0.092, 0.65, 0.4], [0.148, 0.50, 0.61], [0.223, 0.46, 0.59],
		[0.327, 0.504, 0.77], [0.454, 0.431, 0.82], [0.536, 0.244, 0.51], [0.625, 0.180, 0.47],
		[0.696, 0.185, 0.72], [0.777, 0.084, 0.69], [0.857, 0.091, 0.42], [0.898, 0.241, 0.23],
		[0.882, 0.415, 0.31], [0.799, 0.592, 0.54], [0.668, 0.708, 0.77], [0.502, 0.789, 0.76],
		[0.347, 0.855, 0.42], [0.235, 0.816, 0.57], [0.158, 0.713, 0.78], [0.166, 0.616, 0.33],
		[0.228, 0.541, 0.24], [0.348, 0.518, 0.14]
	],
	inputLatent: [
		[0.022, 0.73, 0.29], [0.057, 0.804, 0.34], [0.137, 0.828, 0.42], [0.203, 0.759, 0.58],
		[0.196, 0.663, 0.68], [0.273, 0.600, 0.67], [0.368, 0.558, 0.40], [0.498, 0.592, 0.36],
		[0.655, 0.623, 0.45], [0.799, 0.544, 0.53], [0.880, 0.385, 0.57], [0.918, 0.296, 0.41],
		[0.937, 0.333, 0.29], [0.888, 0.489, 0.32], [0.742, 0.689, 0.46], [0.585, 0.781, 0.50],
		[0.433, 0.829, 0.50], [0.292, 0.827, 0.38], [0.180, 0.767, 0.27], [0.092, 0.689, 0.16]
	],
	hidden: [
		[0.133, 0.607, 0.18], [0.222, 0.572, 0.24], [0.308, 0.472, 0.28], [0.402, 0.459, 0.39],
		[0.504, 0.453, 0.40], [0.551, 0.362, 0.53], [0.564, 0.236, 0.41], [0.605, 0.125, 0.31],
		[0.697, 0.120, 0.34], [0.770, 0.186, 0.50], [0.788, 0.316, 0.41], [0.748, 0.423, 0.30],
		[0.661, 0.494, 0.34], [0.583, 0.492, 0.33], [0.524, 0.422, 0.28], [0.514, 0.349, 0.21]
	]
};

const MATERIAL = {
	outputLatent: {
		id: 0,
		fibers: 121,
		mobileFibers: 86,
		width: 1,
		phase: 0,
		twist: 12.7,
		light: 1,
		softness: 0,
		cool: [104, 127, 105],
		warm: [250, 212, 162]
	},
	inputLatent: {
		id: 1,
		fibers: 80,
		mobileFibers: 58,
		width: 0.72,
		phase: 2.7,
		twist: 9.4,
		light: 0.9,
		softness: 0.19,
		cool: [39, 104, 111],
		warm: [155, 228, 211]
	},
	hidden: {
		id: 2,
		fibers: 62,
		mobileFibers: 45,
		width: 0.77,
		phase: 1.25,
		twist: 8.8,
		light: 0.78,
		softness: 0.29,
		cool: [77, 78, 110],
		warm: [198, 189, 228]
	}
};

function buildLayer(
	rows: FieldRow[],
	stream: FieldStream,
	width: number,
	height: number,
	firstFrame: number,
	frameSpan: number
): LayerGeometry {
	const surface: FieldPoint[][] = [];
	const counts = new Int32Array(DEPTH_BINS);
	const end = rows.length - 1;
	if (end < 0) return { surface, counts, segments: new Float32Array(), bins: new Uint8Array() };
	const material = MATERIAL[stream];
	const mobile = width < 650;
	const frameTime = (row: number) => (rows[row].frame - firstFrame) / frameSpan;
	const swells = rows.map((row) => row.height.reduce((sum, v) => sum + v, 0) / CHANNELS);
	// The first signed cosine component of each latent vector steers the fold. A temporal
	// low-pass filter lets individual frame values vary without introducing corners in the fold.
	const cosines = Array.from({ length: CHANNELS }, (_, c) => Math.cos((Math.PI * (c + 0.5)) / CHANNELS));
	const tilts = rows.map((row) => {
		let norm = 0;
		let projection = 0;
		for (let c = 0; c < CHANNELS; c++) {
			norm += row.values[c] ** 2;
			projection += cosines[c] * row.values[c];
		}
		return projection / Math.sqrt(Math.max(0.001, norm * CHANNELS));
	});
	const bias = tilts.map((_, r) => {
		let sum = 0;
		for (let d = -9; d <= 9; d++) sum += (10 - Math.abs(d)) * tilts[Math.max(0, Math.min(end, r + d))];
		return sum / 100;
	});
	const mean = bias.reduce((sum, v) => sum + v, 0) / bias.length;
	const dev = Math.sqrt(bias.reduce((sum, v) => sum + (v - mean) ** 2, 0) / bias.length);
	const biases = bias.map((v) => Math.tanh((v - mean) / Math.max(0.008, 1.65 * dev)));
	const guide = GUIDES[stream];
	// Leave headroom around the masthead on tall, narrow screens.
	const sculptureHeight = mobile ? Math.min(height - 72, width * 0.92) : height;
	const yPad = (height - sculptureHeight) * (mobile ? 0.61 : 0.5);
	const control = (index: number) => guide[Math.max(0, Math.min(guide.length - 1, index))];
	const center = (time: number) => {
		const at = Math.min(guide.length - 1, Math.max(0, time * (guide.length - 1)));
		const i = Math.floor(at);
		const f = at - i;
		const f2 = f * f;
		const f3 = f2 * f;
		const a = control(i - 1);
		const b = control(i);
		const c = control(i + 1);
		const d = control(i + 2);
		const component = (axis: number) =>
			((1 - f) ** 3 * a[axis] +
				(3 * f3 - 6 * f2 + 4) * b[axis] +
				(-3 * f3 + 3 * f2 + 3 * f + 1) * c[axis] +
				f3 * d[axis]) /
			6;
		return { x: component(0) * width, y: yPad + component(1) * sculptureHeight, z: component(2) };
	};
	const station = (time: number, swell: number, tilt: number) => {
		// The longer forward arc gives each incoming frame space along the visible sweep.
		const track = 0.11 * time + 0.89 * time ** 2.08;
		const pos = center(track);
		const before = center(track - 0.004);
		const after = center(track + 0.004);
		const dx = after.x - before.x;
		const dy = after.y - before.y;
		const length = Math.hypot(dx, dy) || 1;
		const tx = dx / length;
		const ty = dy / length;
		const phase = 0.72 + material.twist * track + 0.58 * tilt + 1.28 * swell + material.phase;
		const taper = Math.min(1, 0.06 + track * 14.1, 0.045 + (1 - track) * 10);
		// The ribbon widens with measured energy and narrows near the ends of the trace.
		const extent =
			Math.min(sculptureHeight, width * 0.72) *
			(0.146 + 0.072 * swell) *
			material.width *
			Math.sqrt(taper);
		const bend = extent * (0.17 * tilt + 0.34 * (swell - 0.32));
		return {
			x: pos.x - ty * bend,
			y: pos.y + tx * bend,
			z: pos.z,
			tx,
			ty,
			extent,
			sin: Math.sin(phase),
			cos: Math.cos(phase),
			phase,
			swell,
			tilt
		};
	};
	const project = (section: ReturnType<typeof station>, c: number, value: number) => {
		const u = (c * 2 - 1) * 1.23;
		const bell = Math.max(0, 1 - (u * u) / 1.55);
		const bend = Math.sin(3.7 * u + 0.79 * section.phase) * (0.19 + 0.14 * section.swell) * bell;
		const tension = 1 + 0.13 * (value - section.swell);
		const across = (u * section.cos + bend + (value - section.swell) * 0.065) * tension;
		const lift = (u * section.sin + 0.24 * bell * Math.sin(u * 2.3 + section.tilt)) * tension;
		const skew = 0.22 * section.tx - 0.1;
		const rise = -0.45 + 0.2 * section.ty;
		const x = section.x + section.extent * (-section.ty * across + skew * lift);
		const y = section.y + section.extent * (section.tx * across + rise * lift);
		const depth = Math.max(0.02, Math.min(0.99, section.z + 0.215 * lift - 0.11 * bend));
		const incidence = Math.abs(
			section.cos +
				(-section.ty * skew + section.tx * rise) * section.sin +
				0.48 * Math.cos(3.7 * u + 0.79 * section.phase) * bell
		);
		const sheen = Math.exp(-4.4 * incidence * incidence);
		const tone = Math.max(0, Math.min(1, 0.12 + depth * 0.32 + sheen * 0.53 + 0.12 * section.tilt));
		return { x, y, depth, sheen, tone };
	};
	for (let r = 0; r <= end; r++) {
		const section = station(frameTime(r), swells[r], biases[r]);
		surface.push(
			Array.from(rows[r].height, (h, channel) => ({
				...project(section, channel / (CHANNELS - 1), h),
				row: r,
				channel
			}))
		);
	}

	// Each instance is a tapered luminous capsule between adjacent measured cross-sections.
	const start = frameTime(0);
	const duration = frameTime(end) - start;
	const resolution = Math.min(340, Math.max(150, Math.round(width / 3.85)));
	const timeSegments = end === 0 ? 0 : Math.max(1, Math.round(resolution * duration));
	const totalFibers = end === 0 ? CHANNELS : mobile ? material.mobileFibers : material.fibers;
	const vertices = Math.max(1, timeSegments) * totalFibers;
	const unsorted = new Float32Array(vertices * STRIDE);
	const bins = new Uint8Array(vertices);

	const priorSection = new Float32Array(totalFibers * 5);
	let used = 0;
	let left = 0;
	for (let a = 0; a <= timeSegments; a++) {
		const t = start + (timeSegments ? (duration * a) / timeSegments : 0);
		while (left + 1 < end && frameTime(left + 1) < t) left++;
		const right = Math.min(end, left + 1);
		const span = frameTime(right) - frameTime(left);
		const mix = span > 0 ? Math.min(1, Math.max(0, (t - frameTime(left)) / span)) : 0;
		const linear = (v: number, w: number) => v + (w - v) * mix;
		const swell = linear(swells[left], swells[right]);
		const tilt = linear(biases[left], biases[right]);
		const section = station(t, swell, tilt);
		for (let fiberIndex = 0; fiberIndex < totalFibers; fiberIndex++) {
			const c = fiberIndex / (totalFibers - 1);
			const channelPosition = c * (CHANNELS - 1);
			const channel = Math.floor(channelPosition);
			const next = Math.min(CHANNELS - 1, channel + 1);
			const firstValue = linear(rows[left].height[channel], rows[right].height[channel]);
			const nextValue = linear(rows[left].height[next], rows[right].height[next]);
			const point = project(
				section,
				c,
				firstValue + (nextValue - firstValue) * (channelPosition - channel)
			);
			const fiber = grain(fiberIndex + 927);
			const edge = Math.max(0, 1 - Math.abs(2 * c - 1) ** 3.1);
			const shimmer = 0.85 + 0.15 * fiber;
			const thickness = (mobile ? 0.29 : 0.41) + 0.25 * point.sheen + 0.22 * fiber + material.softness;
			const intensity =
				(0.14 + 0.29 * point.depth + 0.43 * point.sheen) *
				(0.15 + 0.85 * edge) *
				shimmer *
				material.light;
			const offset = fiberIndex * 5;
			if (a || !timeSegments) {
				const dx = a ? (point.x - priorSection[offset]) * 0.5 : 0;
				const dy = a ? (point.y - priorSection[offset + 1]) * 0.5 : 0;
				const z = a ? (point.depth + priorSection[offset + 2]) * 0.5 : point.depth;
				const target = used * STRIDE;
				unsorted[target] = point.x - dx;
				unsorted[target + 1] = point.y - dy;
				unsorted[target + 2] = thickness;
				unsorted[target + 3] = a ? (intensity + priorSection[offset + 3]) * 0.5 : intensity;
				unsorted[target + 4] = z;
				const warmth = a ? (point.tone + priorSection[offset + 4]) * 0.5 : point.tone;
				unsorted[target + 5] = 2 * material.id + warmth;
				unsorted[target + 6] = t;
				unsorted[target + 7] = dx;
				unsorted[target + 8] = dy;
				const bin = Math.min(DEPTH_BINS - 1, Math.floor(z * DEPTH_BINS));
				bins[used++] = bin;
				counts[bin]++;
			}
			priorSection[offset] = point.x;
			priorSection[offset + 1] = point.y;
			priorSection[offset + 2] = point.depth;
			priorSection[offset + 3] = intensity;
			priorSection[offset + 4] = point.tone;
		}
	}
	return { surface, segments: unsorted, bins, counts };
}

function makeSculpture(layers: FieldLayers, width: number, height: number, dpr: number): Sculpture {
	const available = STREAMS.filter((stream) => layers[stream].length);
	const firstFrame = available.length
		? Math.min(...available.map((stream) => layers[stream][0].frame))
		: 0;
	const lastFrame = available.length
		? Math.max(...available.map((stream) => layers[stream].at(-1)!.frame))
		: 0;
	const span = Math.max(1, lastFrame - firstFrame);
	const surfaces: Record<FieldStream, FieldPoint[][]> = {
		outputLatent: [],
		inputLatent: [],
		hidden: []
	};
	const geometries = available.map((stream) => {
		const geometry = buildLayer(layers[stream], stream, width, height, firstFrame, span);
		surfaces[stream] = geometry.surface;
		return geometry;
	});

	// Sort all three materials together so their strands can pass in front of one another.
	const offsets = new Int32Array(DEPTH_BINS);
	let vertexCount = 0;
	for (let bin = 0; bin < DEPTH_BINS; bin++) {
		offsets[bin] = vertexCount;
		for (const geometry of geometries) vertexCount += geometry.counts[bin];
	}
	const stamps = new Float32Array(vertexCount * STRIDE);
	for (const { segments, bins } of geometries) {
		for (let i = 0; i < bins.length; i++) {
			const target = offsets[bins[i]]++ * STRIDE;
			const source = i * STRIDE;
			for (let n = 0; n < STRIDE; n++) stamps[target + n] = segments[source + n];
		}
	}
	return { layers, width, height, dpr, firstFrame, lastFrame, surfaces, stamps, rasters: {} };
}

function rasterize(sculpture: Sculpture, focusedStream: FieldStream) {
	const backing = document.createElement('canvas');
	backing.width = Math.round(sculpture.width * sculpture.dpr);
	backing.height = Math.round(sculpture.height * sculpture.dpr);
	const ctx = backing.getContext('2d');
	if (!ctx) return backing;
	ctx.scale(sculpture.dpr, sculpture.dpr);
	ctx.lineCap = 'round';
	const s = sculpture.stamps;
	// Batch fibers with similar lighting into paths for the Canvas 2D fallback.
	const paths = new Map<number, Path2D>();
	for (let i = 0; i < s.length; i += STRIDE) {
		const z = Math.min(3, Math.floor(s[i + 4] * 4));
		const streamId = Math.floor(s[i + 5] / 2);
		const tone = Math.min(4, Math.floor((s[i + 5] - 2 * streamId) * 5));
		const strength = Math.min(5, Math.floor(s[i + 3] * 6));
		const key = z * 90 + streamId * 30 + tone * 6 + strength;
		const path = paths.get(key) ?? new Path2D();
		paths.set(key, path);
		const x = s[i];
		const y = s[i + 1];
		const dx = s[i + 7];
		const dy = s[i + 8];
		path.moveTo(x - dx, y - dy);
		path.lineTo(x + dx + 0.001, y + dy);
	}
	for (const key of [...paths.keys()].sort((a, b) => a - b)) {
		const z = (Math.floor(key / 90) + 0.5) / 4;
		const stream = STREAMS[Math.floor((key % 90) / 30)];
		const tone = (Math.floor((key % 30) / 6) + 0.5) / 5;
		const strength = (((key % 6) + 0.5) / 6) * (stream === focusedStream ? 1.05 : 0.88);
		const { warm, cool } = MATERIAL[stream];
		const rgb = cool.map((v, k) => Math.round((v + (warm[k] - v) * tone) * (0.66 + 0.34 * z)));
		ctx.strokeStyle = `rgba(${rgb.join(',')},${strength})`;
		ctx.lineWidth = 0.57 + 0.54 * strength;
		ctx.stroke(paths.get(key)!);
	}
	return backing;
}

function annotate(
	ctx: CanvasRenderingContext2D,
	sculpture: Sculpture,
	stream: FieldStream,
	selected: number
) {
	const { width, height } = sculpture;
	const rows = sculpture.layers[stream];
	const surface = sculpture.surfaces[stream];
	if (selected < 0 || !rows[selected]) return;
	const compact = width < 650;
	const focus = surface[selected][Math.round(CHANNELS * 0.55)];
	const right = focus.x < width * 0.48;
	const direction = right ? 1 : -1;
	const sign = focus.y > height * 0.2 ? -1 : 1;
	const x = focus.x + direction * (compact ? 17 : 34);
	const y = Math.max(compact ? 75 : 50, focus.y + sign * (compact ? 13 : 24));
	ctx.lineWidth = 0.8;
	ctx.strokeStyle = 'rgba(223,216,190,.56)';
	ctx.beginPath();
	ctx.moveTo(focus.x, focus.y);
	ctx.lineTo(x, y);
	ctx.lineTo(x + direction * 22, y);
	ctx.stroke();
	ctx.fillStyle = 'rgb(' + MATERIAL[stream].warm.join(',') + ')';
	ctx.beginPath();
	ctx.arc(focus.x, focus.y, compact ? 2.3 : 3, 0, Math.PI * 2);
	ctx.fill();
	const label = stream === 'hidden' ? 'Hidden' : stream === 'inputLatent' ? 'Microphone' : 'Voice';
	const time = ((rows[selected].frame - 1) / FRAMES_PER_SECOND).toFixed(2);
	ctx.font = `${compact ? 12 : 15}px Georgia,serif`;
	ctx.textAlign = right ? 'left' : 'right';
	ctx.fillStyle = '#d9d8c9';
	ctx.strokeStyle = 'rgba(9,20,23,.8)';
	ctx.lineWidth = 3;
	const text = label + '   ' + time + ' s';
	const labelWidth = ctx.measureText(text).width;
	const labelX = right ? Math.min(width - labelWidth - 8, x + 3) : Math.max(labelWidth + 8, x - 3);
	ctx.strokeText(text, labelX, y - 6);
	ctx.fillText(text, labelX, y - 6);
}

export function paintField(
	canvas: HTMLCanvasElement,
	layers: FieldLayers,
	stream: FieldStream,
	playhead?: number,
	renderer?: FilamentRenderer
): FieldPoint[][] {
	const width = canvas.clientWidth;
	const height = canvas.clientHeight;
	if (width < 1 || height < 1) return [];
	const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
	const w = Math.round(width * dpr);
	const h = Math.round(height * dpr);
	if (canvas.width !== w) canvas.width = w;
	if (canvas.height !== h) canvas.height = h;
	const ctx = canvas.getContext('2d');
	if (!ctx) return [];
	let sculpture = sculptures.get(canvas);
	if (
		!sculpture ||
		sculpture.layers !== layers ||
		sculpture.width !== width ||
		sculpture.height !== height ||
		sculpture.dpr !== dpr
	) {
		sculpture = makeSculpture(layers, width, height, dpr);
		canvas.dataset.streams = STREAMS.filter((stream) => layers[stream].length).join(',');
		sculptures.set(canvas, sculpture);
	}
	ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
	ctx.clearRect(0, 0, width, height);
	const rows = layers[stream];
	const frame = playhead ?? sculpture.lastFrame;
	const selected = rows.findLastIndex((row) => row.frame <= frame);
	const cursor = sculpture.stamps.length
		? Math.max(
				0,
				Math.min(
					1,
					(frame - sculpture.firstFrame) / Math.max(1, sculpture.lastFrame - sculpture.firstFrame)
				)
			)
		: -1;
	if (!renderer?.draw(sculpture.stamps, width, height, dpr, cursor, MATERIAL[stream].id)) {
		const raster = (sculpture.rasters[stream] ??= rasterize(sculpture, stream));
		ctx.drawImage(raster, 0, 0, width, height);
	}
	annotate(ctx, sculpture, stream, selected);
	return sculpture.surfaces[stream];
}
