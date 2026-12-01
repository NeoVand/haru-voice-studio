<script lang="ts">
	import { createFilamentRenderer } from './filament-renderer';
	import type { HaruTrace } from '../haru/trace';
	import {
		allFieldRows,
		hitField,
		paintField,
		type FieldPoint,
		type FieldLayers,
		type FieldStream
	} from './activation-field';

	let {
		history,
		recorded,
		playhead,
		mode,
		oninspect
	}: {
		history: HaruTrace[];
		recorded: boolean;
		playhead?: number;
		mode: FieldStream;
		oninspect?: (frame: number | null) => void;
	} = $props();
	const instructions = $props.id();
	let held = $state.raw<FieldLayers | null>(null);
	let keyboard = $state(false);
	let selectedAt = $state<number | undefined>();
	let selectedMode = $state<FieldStream>();
	let selectedRecording = $state<boolean>();
	let sameSource = $derived(
		selectedAt === playhead && selectedMode === mode && selectedRecording === recorded
	);
	let validHold = $derived(held !== null && sameSource);
	let sample = $state<{
		x: number;
		y: number;
		row: number;
		frame: number;
		channel: number;
		value: number;
	} | null>(null);
	let visibleSample = $derived(sameSource ? sample : null);
	let layers = $derived(allFieldRows(history, recorded ? 120 : 96));
	let activeLayers = $derived(validHold && held ? held : layers);
	let activeRows = $derived(activeLayers[mode]);
	let focusName = $derived(
		mode === 'hidden' ? 'Hidden state' : mode === 'inputLatent' ? 'Microphone' : 'Voice'
	);
	let surface: FieldPoint[][] = [];
	let plotWidth = 1,
		plotHeight = 1;

	function attachPlot(canvas: HTMLCanvasElement) {
		function render() {
			surface = paintField(canvas, activeLayers, mode, playhead, renderer);
			plotWidth = canvas.clientWidth;
			plotHeight = canvas.clientHeight;
		}
		const renderer = createFilamentRenderer(canvas.previousElementSibling as HTMLCanvasElement, render);
		const observer = new ResizeObserver(render);
		observer.observe(canvas);
		$effect(render);
		return () => {
			observer.disconnect();
			renderer.dispose();
		};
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
		selectedMode = mode;
		selectedRecording = recorded;
		if (sample?.frame !== row.frame) oninspect?.(row.frame);
		sample = {
			x: point.x / plotWidth,
			y: point.y / plotHeight,
			row: point.row,
			frame: row.frame,
			channel: point.channel,
			value: row.values[point.channel]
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
		if (validHold) {
			held = null;
			inspect(null);
			return;
		}
		if (!activeRows.length) return;
		if (keyboard) {
			if (!visibleSample) inspect(surface[Math.floor(surface.length / 2)]?.[32] ?? null);
		} else {
			const bounds = (event.currentTarget as HTMLElement).getBoundingClientRect();
			inspect(hitField(surface, event.clientX - bounds.left, event.clientY - bounds.top));
		}
		if (sample) held = activeLayers;
	}

	function navigate(event: KeyboardEvent) {
		keyboard = true;
		if (event.key === 'Escape') {
			held = null;
			inspect(null);
			return;
		}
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
		held = activeLayers;
	}

	function signed(value: number) {
		return value.toLocaleString('en-US', { signDisplay: 'exceptZero', maximumSignificantDigits: 5 });
	}
</script>

<div class="atlas-plot">
	<span id={instructions} class="sr-only">
		Voice, microphone, and hidden-state strands share this sculpture. Arrow keys inspect a frame and channel
		of the focused signal. Enter pins all three signals. Escape releases them.
	</span>
	<canvas class="ink-layer" aria-hidden="true"></canvas><canvas aria-hidden="true" {@attach attachPlot}
	></canvas>
	{#if activeRows.length}
		<button
			type="button"
			class="field-hit"
			aria-label="Inspect activation field"
			aria-pressed={validHold}
			aria-describedby={instructions}
			onpointermove={hover}
			onpointerdown={hover}
			onpointerleave={() => {
				if (!validHold) inspect(null);
			}}
			onkeydown={navigate}
			onclick={toggle}
		></button>
		{#if visibleSample}
			<div
				class="field-target"
				style:left={visibleSample.x * 100 + '%'}
				style:top={visibleSample.y * 100 + '%'}
			></div>
			<output
				class="field-value"
				aria-live={keyboard ? 'polite' : 'off'}
				style:left={'clamp(91px, ' + visibleSample.x * 100 + '%, calc(100% - 91px))'}
				style:top={Math.max(0.1, visibleSample.y - 0.055) * 100 + '%'}
			>
				{focusName} · F{visibleSample.frame} · {mode === 'hidden' ? 'Group' : 'Ch.'}
				{visibleSample.channel + 1} <b>{signed(visibleSample.value)}</b>
			</output>
		{/if}
	{/if}
</div>

<style>
	.atlas-plot,
	canvas,
	.field-hit {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
	}
	.atlas-plot {
		overflow: clip;
	}
	canvas {
		display: block;
		pointer-events: none;
		background: transparent;
	}
	.field-hit {
		background: none;
		border: 0;
		cursor: crosshair;
	}
	.field-hit:focus-visible {
		outline-offset: -5px;
	}
	.field-target {
		pointer-events: none;
		position: absolute;
		width: 12px;
		height: 12px;
		border-radius: 50%;
		transform: translate(-50%, -50%);
		background: var(--accent);
		box-shadow: 0 0 0 2px var(--inset-surface);
	}
	.field-value {
		pointer-events: none;
		position: absolute;
		transform: translate(-50%, -50%);
		background: var(--inset-surface);
		color: var(--ink);
		padding: 3px 7px;
		border-left: 1px solid var(--accent);
		font: 12px/1.35 var(--sans);
		white-space: nowrap;
	}
	.field-value b {
		font-weight: 400;
		margin-left: 3px;
	}
</style>
