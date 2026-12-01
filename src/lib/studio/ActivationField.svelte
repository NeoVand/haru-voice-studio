<script lang="ts">
	import type { HaruTrace } from '../haru/trace';
	import { fieldRows, hitField, paintField, type FieldPoint, type FieldRow, type FieldStream } from './activation-field';

	let { history, recorded, playhead, oninspect }: {
		history: HaruTrace[]; recorded: boolean; playhead?: number; oninspect?: (frame: number | null) => void;
	} = $props();
	const instructions = $props.id();
	const modes = [
		{ key: 'outputLatent', label: 'Speech output', description: '64 audio values predicted by Haru’s speech head for each frame.' },
		{ key: 'inputLatent', label: 'Microphone', description: '64 audio values encoded from each microphone frame.' },
		{ key: 'hidden', label: 'Hidden state', description: 'Root mean square of 40 final hidden features per group, sampled every third frame.' }
	] as const;
	let mode = $state<FieldStream>('outputLatent');
	let held = $state.raw<FieldRow[] | null>(null);
	let keyboard = $state(false);
	let selectedAt = $state<number | undefined>();
	let validHold = $derived(held !== null && selectedAt === playhead);
	let sample = $state<{ x: number; y: number; row: number; frame: number; channel: number; value: number } | null>(null);
	let visibleSample = $derived(selectedAt === playhead ? sample : null);
	let rows = $derived(fieldRows(history, mode, recorded ? 120 : 96));
	let activeRows = $derived(validHold && held ? held : rows);
	let surface: FieldPoint[][] = [];
	let plotWidth = 1, plotHeight = 1;

	function attachPlot(canvas: HTMLCanvasElement) {
		const render = () => {
			surface = paintField(canvas, activeRows, mode, playhead);
			plotWidth = canvas.clientWidth;
			plotHeight = canvas.clientHeight;
		};
		const observer = new ResizeObserver(render);
		observer.observe(canvas);
		$effect(render);
		return () => observer.disconnect();
	}

	function selectStream(next: FieldStream) {
		mode = next;
		held = null;
		inspect(null);
	}

	function inspect(point: FieldPoint | null) {
		if (!point) {
			if (sample) oninspect?.(null);
			sample = null;
			return;
		}
		const row = activeRows[point.row];
		if (!row) return;
		selectedAt = playhead;
		if (sample?.frame !== row.frame) oninspect?.(row.frame);
		sample = {
			x: point.x / plotWidth, y: point.y / plotHeight,
			row: point.row, frame: row.frame, channel: point.channel, value: row.values[point.channel]
		};
	}

	function hover(event: PointerEvent) {
		if (validHold) return;
		if (held) held = null;
		keyboard = false;
		const bounds = (event.currentTarget as HTMLElement).getBoundingClientRect();
		inspect(hitField(surface, event.clientX - bounds.left, event.clientY - bounds.top));
	}

	function toggle(event: MouseEvent) {
		keyboard = event.detail === 0;
		if (validHold) { held = null; inspect(null); return; }
		if (!activeRows.length) return;
		if (keyboard) {
			if (!visibleSample) inspect(surface[Math.floor(surface.length / 2)]?.[32] ?? null);
		} else {
			const bounds = (event.currentTarget as HTMLElement).getBoundingClientRect();
			inspect(hitField(surface, event.clientX - bounds.left, event.clientY - bounds.top));
		}
		if (sample) held = activeRows;
	}

	function navigate(event: KeyboardEvent) {
		keyboard = true;
		if (event.key === 'Escape') { held = null; inspect(null); return; }
		if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key) || !surface.length) return;
		event.preventDefault();
		let row = visibleSample?.row ?? Math.floor(surface.length / 2);
		let channel = visibleSample?.channel ?? 32;
		if (event.key === 'ArrowUp') channel--;
		if (event.key === 'ArrowDown') channel++;
		if (event.key === 'ArrowLeft') row--;
		if (event.key === 'ArrowRight') row++;
		row = Math.max(0, Math.min(surface.length - 1, row));
		inspect(surface[row][Math.max(0, Math.min(63, channel))]);
		held = activeRows;
	}

	function signed(value: number) {
		return value.toLocaleString('en-US', { signDisplay: 'exceptZero', maximumSignificantDigits: 5 });
	}
</script>

<div class="activation-view">
	<div class="field-tools">
		<div class="field-modes" role="group" aria-label="Activation source">
			{#each modes as item (item.key)}
				<button type="button" title={item.description} aria-describedby={instructions + item.key} aria-pressed={mode === item.key} onclick={() => selectStream(item.key)}>{item.label}</button>
				<span class="field-sr" id={instructions + item.key}>{item.description}</span>
			{/each}
		</div>
		<span class="field-dim">{mode === 'hidden' ? '64 groups × 40' : '64 channels'}</span>
	</div>
	<span id={instructions} class="field-sr">Arrow keys select a frame and channel. Press Enter to hold or release the selection.</span>
	<div class="field-plot">
		<canvas aria-hidden="true" {@attach attachPlot}></canvas>
		{#if activeRows.length}
			<button type="button" class="field-hit" aria-label="Inspect activation field" aria-pressed={validHold}
				aria-describedby={instructions}
				onpointermove={hover} onpointerdown={hover} onpointerleave={() => { if (!validHold) inspect(null); }}
				onkeydown={navigate} onclick={toggle}></button>
			{#if visibleSample}
				<div class="field-target" style:left={visibleSample.x * 100 + '%'} style:top={visibleSample.y * 100 + '%'}></div>
			{/if}
		{:else}
			<span class="no-samples">Waiting for {mode === 'hidden' ? 'a hidden-state sample' : 'audio frames'}…</span>
		{/if}
	</div>
	<div class="field-foot">
		<div class="field-range">
			{#if activeRows.length}
				<span class="scale-line"></span>
				<span>Height is local RMS</span>
			{/if}
		</div>
		{#if visibleSample}
			<output class="value" aria-live={keyboard ? 'polite' : 'off'}>F{visibleSample.frame} <i>/</i> {mode === 'hidden' ? 'Group' : 'Ch'} {visibleSample.channel + 1} <b>{signed(visibleSample.value)}</b></output>
		{:else}
			<span class="inspect-hint"><span aria-hidden="true">⌖</span> Explore trace</span>
		{/if}
	</div>
</div>

<style>
	.activation-view {
		color: #d9dbe7;
		min-width: 0;
		background: radial-gradient(ellipse at 52% 52%, #1d213b 0%, #171b2e 46%, #111522 78%);
	}
	.field-tools, .field-foot { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
	.field-tools { padding: 3px clamp(15px, 2vw, 25px) 0; }
	.field-modes { display: inline-flex; gap: 2px; padding: 3px; border: 1px solid #36394b; border-radius: 7px; }
	.field-modes button {
		font: inherit; font-size: 12px; font-weight: 520; white-space: nowrap;
		padding: 6px 12px; border-radius: 4px; border: 0; background: transparent; color: #b2b5c8; cursor: pointer;
	}
	.field-modes button[aria-pressed='true'] { background: #36394c; color: #faf9ff; }
	.field-modes button:hover { color: #fff; background: #2b2e41; }
	.field-dim, .field-foot { color: #aeb4cd; font-size: 11px; font-variant-numeric: tabular-nums; }
	.field-dim { text-align: right; }
	.field-sr { position: absolute; width: 1px; height: 1px; clip-path: inset(50%); overflow: hidden; }
	.field-plot { position: relative; width: 100%; height: clamp(232px, 24vw, 342px); }
	canvas { display: block; width: 100%; height: 100%; }
	.field-hit { position: absolute; inset: 0; border: 0; background: transparent; cursor: crosshair; padding: 0; width: 100%; height: 100%; border-radius: 4px; }
	.field-hit:focus-visible { outline: 2px solid #bab2ff; outline-offset: -3px; }
	.field-modes button:focus-visible { outline: 2px solid #cbc4ff; outline-offset: -1px; }
	.field-target {
		position: absolute; pointer-events: none; width: 11px; height: 11px; transform: translate(-50%, -50%); border-radius: 100%;
		border: 1.5px solid #fff; box-shadow: 0 0 0 3px #15182a80; background: #2d244a99;
	}
	.field-target::after { content: ''; position: absolute; inset: 3px; border-radius: 50%; background: #fff; }
	.no-samples { position: absolute; top: 46%; width: 100%; text-align: center; font-size: 14px; color: #bdc2d6; }
	.field-foot { min-height: 28px; padding: 0 clamp(15px, 2vw, 25px) 15px; }
	.field-range { display: inline-flex; align-items: center; gap: 8px; }
	.scale-line { width: 22px; height: 1px; background: #7d849f; position: relative; }
	.scale-line::before, .scale-line::after { content: ''; position: absolute; width: 1px; height: 5px; top: -2px; background: #7d849f; }
	.scale-line::after { right: 0; }
	.inspect-hint { display: flex; align-items: center; gap: 5px; }
	.inspect-hint > span { color: #d4bcff; font-size: 17px; line-height: .9; }
	.value { color: #e4e4f2; }
	.value i { color: #9298b2; margin: 0 2px; }
	.value b { color: #dbbfff; font-weight: 600; margin-left: 5px; }
	@media (max-width: 620px) {
		.field-tools { padding-inline: 15px; }
		.field-modes button { font-size: 11px; padding: 6px 9px; }
		.field-plot { height: 249px; }
		.field-dim { font-size: 10px; }
		.field-foot { padding-inline: 15px; }
	}
	@media (max-width: 430px) { .field-dim { display: none; } }
</style>
