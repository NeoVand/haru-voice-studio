import type { HaruTrace } from '../haru/trace';

export type FieldStream = 'outputLatent' | 'inputLatent' | 'hidden';
export interface FieldRow {
	frame: number;
	values: number[];
	height: Float32Array;
}
export interface FieldPoint {
	x: number;
	y: number;
	channel: number;
	row: number;
}

const CHANNELS = 64;
const MAX_DPR = 1.75;

/** Height shows local RMS across nearby channels and frames. Point inspection uses the raw value. */
export function fieldRows(history: HaruTrace[], stream: FieldStream, maxRows = 96): FieldRow[] {
	const rows: FieldRow[] = [];
	const energy: Float32Array[] = [];
	for (const sample of history.slice(-maxRows)) {
		const values = sample[stream];
		if (values?.length !== CHANNELS) continue;
		const filtered = new Float32Array(CHANNELS);
		for (let c = 0; c < CHANNELS; c++) {
			for (let d = -4; d <= 4; d++) {
				const value = values[Math.max(0, Math.min(CHANNELS - 1, c + d))];
				filtered[c] += value * value * (5 - Math.abs(d)) / 25;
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
			for (let d = -2; d <= 2; d++) local += energy[Math.max(0, Math.min(rows.length - 1, r + d))][c] * (3 - Math.abs(d)) / 9;
			heights[r * CHANNELS + c] = rows[r].height[c] = Math.sqrt(local);
		}
	}
	heights.sort();
	const lo = heights[Math.floor(.04 * (heights.length - 1))];
	const hi = heights[Math.ceil(.99 * (heights.length - 1))];
	const range = Math.max(1e-6, hi - lo);
	for (const row of rows) {
		for (let c = 0; c < CHANNELS; c++) row.height[c] = Math.max(0, 1.25 * Math.tanh((row.height[c] - lo) / range));
	}
	return rows;
}

interface Point { x: number; y: number }

function trace(ctx: CanvasRenderingContext2D, line: Point[], reverse = false) {
	const step = reverse ? -1 : 1;
	let i = reverse ? line.length - 1 : 0;
	ctx.lineTo(line[i].x, line[i].y);
	while (i + step !== (reverse ? -1 : line.length)) {
		const next = i + step;
		ctx.quadraticCurveTo(line[i].x, line[i].y, (line[i].x + line[next].x) * 0.5, (line[i].y + line[next].y) * 0.5);
		i = next;
	}
	ctx.lineTo(line[i].x, line[i].y);
}

/** Orthographic channel × time surface. Its only displacement is measured activation. */
export function paintField(canvas: HTMLCanvasElement, rows: FieldRow[], stream: FieldStream, playhead?: number): FieldPoint[][] {
	const width = canvas.clientWidth, height = canvas.clientHeight;
	if (width < 1 || height < 1) return [];
	const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
	const w = Math.round(width * dpr), h = Math.round(height * dpr);
	if (canvas.width !== w) canvas.width = w;
	if (canvas.height !== h) canvas.height = h;
	const ctx = canvas.getContext('2d');
	if (!ctx) return [];
	ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
	ctx.clearRect(0, 0, width, height);
	if (!rows.length) return [];
	const compact = width < 540;
	const startX = compact ? .075 : .065;
	const span = compact ? .745 : .73;
	const recede = 1 - startX * 2 - span;
	const first = rows[0].frame, last = rows[rows.length - 1].frame;
	const project = (t: number, c: number, value = 0): Point => ({
		x: width * (startX + span * t + recede * (1 - c)),
		y: height * (.615 + c * .275 - .08 * t - value * .385)
	});
	const surface: FieldPoint[][] = rows.map((row, i) => {
		const time = last > first ? (row.frame - first) / (last - first) : .5;
		return Array.from(row.height, (value, channel) => ({
			...project(time, channel / (CHANNELS - 1), value), row: i, channel
		}));
	});
	const line = (a: Point, b: Point) => {
		ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
	};
	// A fine reference plane marks zero activation without obscuring the ridges.
	ctx.strokeStyle = 'rgba(146,154,197,.16)';
	ctx.lineWidth = .65;
	ctx.setLineDash([2, 5]);
	ctx.beginPath();
	for (let t = 0; t <= 4; t++) line(project(t / 4, -.028), project(t / 4, 1.022));
	for (let c = 0; c <= 4; c++) line(project(-.07, c / 4), project(1.08, c / 4));
	ctx.stroke();
	ctx.setLineDash([]);

	// Draw each true channel ridge from back to front. Fine strand highlights track local energy.
	const hue = stream === 'inputLatent' ? [[65,224,218],[94,166,255],[199,154,255]]
		: stream === 'hidden' ? [[104,179,251],[179,146,255],[255,207,150]]
		: [[102,185,255],[177,143,255],[252,176,188]];
	const gradient = (brightness: number, alpha: number) => {
		const g = ctx.createLinearGradient(width * .09, 0, width * .89, 0);
		hue.forEach((rgb, i) => g.addColorStop(i / 2, `rgba(${rgb.map(v => Math.min(255,Math.round(v * brightness))).join(',')},${alpha})`));
		return g;
	};
	const streak = gradient(1.17, .95);
	const frontStreak = gradient(1.62, 1);
	const sheet = gradient(.25, .73);
	const mesh = gradient(1.10, .45);
	const points = gradient(1.5, 1);
	ctx.lineJoin = 'round'; ctx.lineCap = 'round';
	let previous: FieldPoint[] | null = null;
	for (let c = 0; c < CHANNELS; c++) {
		const ridge = surface.map(row => row[c]);
		if (previous) {
			ctx.fillStyle = sheet;
			ctx.beginPath();
			ctx.moveTo(ridge[0].x, ridge[0].y);
			trace(ctx, ridge);
			trace(ctx, previous, true);
			ctx.closePath(); ctx.fill();
			ctx.beginPath();
			for (let r = 0; r < rows.length; r += 2) line(previous[r], ridge[r]);
			ctx.strokeStyle = mesh; ctx.lineWidth = .60; ctx.stroke();
		}
		ctx.beginPath();
		ctx.moveTo(ridge[0].x, ridge[0].y);
		trace(ctx, ridge);
		ctx.strokeStyle = c % 9 === 0 || c === CHANNELS - 1 ? frontStreak : streak;
		ctx.lineWidth = c === CHANNELS - 1 ? 1.75 : c % 9 === 0 ? 1.18 : .8;
		ctx.stroke();
		ctx.fillStyle = points;
		if (c % 2 === 0) {
			for (let r = 0; r < rows.length; r++) {
				if (rows[r].height[c] > .45 || r % 3 === 0) ctx.fillRect(ridge[r].x - .6, ridge[r].y - .6, 1.2, 1.2);
			}
		}
		previous = ridge;
	}
	const floor = (t: number, c: number) => project(t, c, -.035);
	const selected = playhead !== undefined ? rows.findLastIndex(row => row.frame <= playhead) : -1;
	let marker: Point | null = null;
	if (selected >= 0) {
		const time = (rows[selected].frame - first) / Math.max(1, last - first);
		const ridge = surface[selected];
		ctx.beginPath();
		ctx.moveTo(ridge[0].x, ridge[0].y);
		trace(ctx, ridge);
		ctx.lineTo(project(time, 1).x, project(time, 1).y);
		ctx.lineTo(project(time, 0).x, project(time, 0).y);
		ctx.closePath();
		ctx.fillStyle = 'rgba(255,210,166,.095)'; ctx.fill();
		ctx.beginPath();
		ctx.moveTo(ridge[0].x, ridge[0].y);
		trace(ctx, ridge);
		ctx.strokeStyle = '#ffe0b7'; ctx.lineWidth = 1.45; ctx.stroke();
		marker = floor(time, 1.04);
		ctx.beginPath(); line(ridge[CHANNELS - 1], marker);
		ctx.setLineDash([2,3]); ctx.strokeStyle = '#e5ba91'; ctx.lineWidth = .9; ctx.stroke(); ctx.setLineDash([]);
	}
	ctx.font = `500 ${compact ? 9 : 10}px "DM Sans", sans-serif`;
	ctx.fillStyle = '#b2b6ce';
	ctx.strokeStyle = '#777e98';
	ctx.lineWidth = .75;
	ctx.textAlign = 'center';
	for (const fraction of [0, .5, 1]) {
		const p = floor(fraction, 1.04);
		if (marker && Math.abs(marker.x - p.x) < (compact ? 23 : 31)) continue;
		ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(p.x, p.y + 4); ctx.stroke();
		const frame = Math.round(first + (last - first) * fraction);
		ctx.fillText(fraction === 0 ? 'Frame ' + frame : String(frame), p.x, p.y + 15);
	}
	if (marker) {
		ctx.fillStyle = '#ffdbb3';
		ctx.beginPath(); ctx.moveTo(marker.x, marker.y - 2); ctx.lineTo(marker.x + 3, marker.y + 2); ctx.lineTo(marker.x - 3, marker.y + 2); ctx.closePath(); ctx.fill();
		ctx.fillText('F' + rows[selected].frame, marker.x, marker.y + 15);
	}
	const groupLabel = stream === 'hidden' ? 'G' : 'Ch';
	for (const [c, n] of [[0, 1], [1, CHANNELS]]) {
		const p = floor(-.016, c);
		ctx.textAlign = 'left';
		ctx.fillStyle = '#b2b6ce';
		const label = `${groupLabel} ${n}`;
		const labelX = Math.max(5, p.x - ctx.measureText(label).width - 5);
		ctx.strokeStyle = '#15192b'; ctx.lineWidth = 3;
		ctx.strokeText(label, labelX, p.y - 3);
		ctx.fillText(label, labelX, p.y - 3);
	}
	return surface;
}

export function hitField(surface: FieldPoint[][], x: number, y: number): FieldPoint | null {
	let best: FieldPoint | null = null, distance = 30 ** 2;
	for (const ridge of surface) {
		for (const point of ridge) {
			const d = (point.x - x) ** 2 + (point.y - y) ** 2;
			if (d <= distance) { best = point; distance = d; }
		}
	}
	return best;
}
