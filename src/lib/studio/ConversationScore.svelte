<script lang="ts">
	import type { HaruTrace } from '../haru/trace';
	import { transcriptTime, type TranscriptLine } from './transcript';
	import {
		makeScore,
		paintScore,
		scoreHit,
		scoreX,
		scoreTicks,
		type StateChange,
		type Score,
		type ScoreSignal
	} from './conversation-score';

	let {
		history,
		markers,
		playhead,
		recorded,
		live,
		canScrub,
		onscrub,
		oninspect,
		transcriptAt
	}: {
		history: HaruTrace[];
		markers: { frame: number; label: string; text: string }[];
		playhead?: number;
		recorded: boolean;
		live: boolean;
		canScrub: boolean;
		onscrub: (frame: number) => void;
		oninspect: (trace: HaruTrace | null) => void;
		transcriptAt?: (frame: number) => TranscriptLine | undefined;
	} = $props();

	const lanes = [
		{ key: 'outputRms', label: 'Voice', tone: '#e8ae86' },
		{ key: 'inputRms', label: 'Microphone', tone: '#91c6b3' },
		{ key: 'hidden', label: 'State change', tone: '#b5a3cc' }
	] as const;
	const guide = $props.id();
	let focus = $state<ScoreSignal>('hidden');
	let size = $state(600);
	let keyboard = $state(false);
	let frozen = $state.raw<HaruTrace[] | null>(null);
	let reading = $state<{
		frame: number;
		y: number;
		signal: ScoreSignal;
		channel?: number;
		x?: number;
	} | null>(null);
	let activeHistory = $derived(frozen ?? history);
	let score = $derived(makeScore(activeHistory));
	let ticks = $derived(scoreTicks(score, size));
	let positionFrame = $derived(playhead ?? score.lastFrame);
	let positionX = $derived(scoreX(score, positionFrame));
	let readX = $derived(reading?.x ?? scoreX(score, reading?.frame ?? positionFrame));
	let readY = $derived(reading?.y ?? (lanes.findIndex((lane) => lane.key === focus) + 0.5) / 3);
	let hit = $derived(scoreHit(score, readX, readY, 1, 1));
	let sample = $derived(hit ? score.frames.get(hit.frame) : undefined);
	let nearLine = $derived(frozen && hit?.change ? transcriptAt?.(hit.frame) : undefined);
	let voiceLevel = $derived(scoreHit(score, readX, 1 / 6, 1, 1)?.value);
	let micLevel = $derived(scoreHit(score, readX, 1 / 2, 1, 1)?.value);
	let readLane = $derived(lanes.find((lane) => lane.key === (hit?.signal ?? focus))!);
	let vector = $derived(readLane.key === 'outputRms' ? sample?.outputLatent : sample?.inputLatent);
	let channel = $derived(reading?.channel ?? peakIndex(vector));
	let raw = $derived(vector?.[channel]);
	let elapsed = $derived(Math.max(0, (positionFrame - 1) / 7.5));
	let pinLabel = $derived(frozen ? 'Unpin score reading' : 'Inspect conversation score');

	function peakIndex(values?: number[] | null) {
		if (!values?.length) return 0;
		let peak = 0;
		for (let i = 1; i < values.length; i++) if (Math.abs(values[i]) > Math.abs(values[peak])) peak = i;
		return peak;
	}

	function db(value: number | null | undefined) {
		if (value == null) return 'No sample';
		if (value === 0) return 'Silent';
		return (20 * Math.log10(value)).toFixed(1).replace('-', '−') + ' dBFS';
	}

	function audioContext(row?: HaruTrace) {
		if (!row) return 'Audio unavailable';
		const voice = row.outputRms > 0.002;
		if (row.inputRms == null) return voice ? 'Haru audible · mic unavailable' : 'Mic unavailable';
		const mic = row.inputRms > 0.002;
		if (mic && voice) return 'Voice and mic audible';
		if (voice) return 'Haru audible';
		return mic ? 'Mic audible' : 'Both quiet';
	}

	function inspectPeak(change: StateChange) {
		if (canScrub) onscrub(change.frame);
		inspect(scoreX(score, change.frame), 5 / 6);
		frozen = activeHistory;
	}

	function attachCanvas(canvas: HTMLCanvasElement) {
		let scheduled = 0;
		let visible = true;
		let latest: Score;
		function requestPaint() {
			if (scheduled || !visible || document.hidden) return;
			scheduled = requestAnimationFrame(() => {
				scheduled = 0;
				if (visible && !document.hidden && latest) paintScore(canvas, latest);
			});
		}
		const resize = new ResizeObserver(([entry]) => {
			size = entry.contentRect.width;
			requestPaint();
		});
		const visibility = new IntersectionObserver(([entry]) => {
			visible = entry.isIntersecting;
			if (visible) requestPaint();
		});
		resize.observe(canvas);
		visibility.observe(canvas);
		document.addEventListener('visibilitychange', requestPaint);
		function syncCanvas() {
			latest = score;
			requestPaint();
		}
		$effect(syncCanvas);
		return () => {
			resize.disconnect();
			visibility.disconnect();
			document.removeEventListener('visibilitychange', requestPaint);
			cancelAnimationFrame(scheduled);
		};
	}

	export function clearReading() {
		frozen = null;
		reading = null;
		oninspect(null);
	}

	function choose(signal: ScoreSignal) {
		clearReading();
		focus = signal;
	}

	function inspect(x: number, y: number, chosenChannel?: number) {
		const selection = scoreHit(score, x, y, 1, 1);
		if (!selection) return;
		const pointX = selection.change ? scoreX(score, selection.frame) : x;
		if (reading?.x === pointX && reading.frame === selection.frame && reading.signal === selection.signal && reading.channel === chosenChannel) return;
		reading = { frame: selection.frame, x: pointX, y, signal: selection.signal, channel: chosenChannel };
		focus = selection.signal;
		oninspect(score.frames.get(selection.frame) ?? null);
	}

	function hover(event: PointerEvent) {
		if (frozen) return;
		keyboard = false;
		const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
		inspect(
			Math.max(0, Math.min(0.999999, (event.clientX - rect.left) / rect.width)),
			Math.max(0, Math.min(0.999999, (event.clientY - rect.top) / rect.height))
		);
	}

	function pin() {
		if (frozen) {
			clearReading();
			return;
		}
		if (!hit) return;
		if (!reading) inspect(readX, readY);
		frozen = activeHistory;
	}

	function navigate(event: KeyboardEvent) {
		keyboard = true;
		if (event.key === 'Escape') {
			clearReading();
			return;
		}
		if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(event.key) || !hit)
			return;
		event.preventDefault();
		const step = focus === 'hidden' ? 3 : 1;
		const delta = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0;
		const frame =
			event.key === 'Home'
				? score.firstFrame
				: event.key === 'End'
					? score.lastFrame
					: Math.max(score.firstFrame, Math.min(score.lastFrame, hit.frame + delta));
		const nextChannel = Math.max(
			0,
			Math.min(63, channel + (event.key === 'ArrowUp' ? -1 : event.key === 'ArrowDown' ? 1 : 0))
		);
		inspect(scoreX(score, frame), readY, focus === 'hidden' ? undefined : nextChannel);
		frozen = activeHistory;
	}

	function seek(value: number) {
		onscrub(value);
	}
</script>

<section class="score" aria-labelledby={guide + '-title'}>
	<header class="score-heading">
		<div>
			<h2 id={guide + '-title'}>Conversation score</h2>
			<p>{live ? 'Live window' : history.length ? score.frames.size + ' frames' : 'Awaiting audio'}</p>
		</div>
		<span class="duration">
			{history.length ? ((history.at(-1)!.frame - history[0].frame + 1) / 7.5).toFixed(1) + ' s' : '—'}
		</span>
	</header>
	<div class="score-layout">
		<span class="axis-name">Time <span>/ s</span></span>
		<div class="ruler">
			{#each ticks as tick (tick.time)}
				<span
					class="tick"
					style:left={tick.x * 100 + '%'}
					style:--align={tick.x > 0.98 ? '-100%' : tick.x < 0.02 ? '0%' : '-50%'}
				>
					{Number(tick.time.toFixed(1))}
				</span>
			{/each}
			{#if history.length}
				<span class="time-flag" style:left={`clamp(21px, ${positionX * 100}%, calc(100% - 21px))`}>
					{elapsed.toFixed(2)} s
				</span>
			{/if}
			{#if history.length && canScrub}
				<input
					type="range"
					min={score.firstFrame}
					max={score.lastFrame}
					step="1"
					value={positionFrame}
					aria-label={recorded ? 'Example trace position' : 'Session trace position'}
					aria-valuetext={'Frame ' + positionFrame + ', ' + elapsed.toFixed(2) + ' seconds'}
					oninput={(event) => seek(event.currentTarget.valueAsNumber)}
				/>
			{/if}
		</div>
		<div class="lane-heads" role="group" aria-label="Inspect signal">
			{#each lanes as lane (lane.key)}
				<button
					type="button"
					class="lane-head"
					style:--signal={lane.tone}
					aria-label={lane.label}
					title={lane.key === 'hidden'
						? 'Change in hidden activity from the previous sample. The baseline is 0%.'
						: lane.label + ' · shared audio scale ±' + score.rmsCeiling.toFixed(2) + ' RMS'}
					aria-pressed={focus === lane.key}
					onclick={() => choose(lane.key)}
				>
					<span class="lane-name">
						<svg viewBox="0 0 24 12" aria-hidden="true">
							<path
								d={lane.key === 'hidden'
									? 'M1 10h3l4-6 4 4 4-7 4 6h3'
									: lane.key === 'inputRms'
										? 'M1 6h3l2-2 2 5 2-8 2 10 3-8 2 5 2-2h4'
										: 'M1 6h4c2 0 3-5 5-5s3 10 5 10 3-5 5-5h3'}
							/>
						</svg>
						{lane.label}
					</span>
					<span class="lane-measure">
						{lane.key === 'hidden' ? '0–' + score.changeCeiling + '%' : db(lane.key === 'outputRms' ? voiceLevel : micLevel)}
					</span>
				</button>
			{/each}
		</div>
		<div class="score-paper">
			<canvas aria-hidden="true" {@attach attachCanvas}></canvas>
			{#if history.length}
				<i class="cursor" style:left={positionX * 100 + '%'}></i>
				{#if reading}<i class="reading-line" style:left={readX * 100 + '%'}></i>{/if}
				<button
					class="score-hit"
					type="button"
					aria-label={pinLabel}
					aria-describedby={guide}
					aria-pressed={!!frozen}
					onpointermove={hover}
					onpointerdown={hover}
					onpointerleave={() => {
						if (!frozen) clearReading();
					}}
					onclick={pin}
					onkeydown={navigate}
				></button>
				{#each markers as marker (marker.frame)}
					<button
						type="button"
						class="phrase-mark"
						style:left={scoreX(score, marker.frame) * 100 + '%'}
						title={marker.text}
						aria-label={'Seek to ' + marker.text}
						onclick={() => seek(marker.frame)}
					>
						{marker.label}
					</button>
				{/each}
			{:else}
				<span class="waiting">Waiting for model frames</span>
			{/if}
		</div>
	</div>
	<div class="change-summary">
		<div class="change-explainer">
			<span class="change-swatch" aria-hidden="true"></span>
			<span>Spikes show how far the model’s hidden activity shifted over 0.4 s.</span>
		</div>
		{#if score.peak}
			<div class="change-peaks" aria-label="Largest changes in this window">
				<button type="button" onclick={() => score.peak && inspectPeak(score.peak)}>
					<span>Largest shift</span>
					<b>{score.peak.percent.toFixed(1)}%</b>
					<span>at {((score.peak.frame - 1) / 7.5).toFixed(1)} s · {audioContext(score.frames.get(score.peak.frame))}</span>
				</button>
				{#if score.voicePeak && score.voicePeak !== score.peak}
					<button type="button" onclick={() => score.voicePeak && inspectPeak(score.voicePeak)}>
						<span>Peak during Haru’s voice</span>
						<b>{score.voicePeak.percent.toFixed(1)}%</b>
						<span>at {((score.voicePeak.frame - 1) / 7.5).toFixed(1)} s</span>
					</button>
				{/if}
			</div>
		{/if}
	</div>
	<div class="score-readout">
		{#if hit}
			<output aria-live={keyboard ? 'polite' : 'off'}>
				<span class="frame-index">F{String(hit.frame).padStart(3, '0')}</span>
				<span>{hit.time.toFixed(2)} s</span>
				<span class="reading-signal">{readLane.label}</span>
				{#if hit.signal === 'hidden'}
					{#if hit.change}
						<b>{hit.change.percent.toFixed(1)}%</b>
						<span>{audioContext(sample)}</span>
						{#if nearLine}
							<span class="nearby-line" title={'Transcript at ' + transcriptTime(nearLine.first) + ' · ' + nearLine.text}>
								Text {transcriptTime(nearLine.first)} · “{nearLine.text.trim()}”
							</span>
						{/if}
						{#if hit.change.percent > 0}
							<span class="group-reading" title="Group with the largest absolute change in RMS activation">
								Group {hit.change.group + 1} · {hit.change.before.toFixed(2)} → {hit.change.after.toFixed(2)} RMS
							</span>
						{/if}
					{:else}<span>No paired sample</span>{/if}
				{:else}
					<span>{db(hit.value)}</span>
					<span>Latent {channel + 1} <b>{raw == null ? '—' : raw.toFixed(3).replace('-', '−')}</b></span>
				{/if}
			</output>
			{#if frozen}<button type="button" class="unpin" onclick={clearReading}>Unpin</button>{/if}
		{/if}
		<span id={guide} class="inspect-guide">
			Point to inspect · click to pin<span class="sr-only">
				. Left and right arrows select a frame. For state change, left and right move between samples. For audio, up and down select a latent channel. Escape releases the reading.
			</span>
		</span>
	</div>
</section>

<style>
	.change-summary {
		display: flex;
		flex-wrap: wrap;
		align-items: baseline;
		justify-content: space-between;
		column-gap: 24px;
		padding: 10px 0 6px;
		color: var(--muted);
		font: 12px/1.6 var(--sans);
	}
	.change-explainer, .change-peaks {
		display: flex;
		align-items: center;
		gap: 8px;
	}
	.change-swatch {
		width: 12px;
		height: 2px;
		flex: 0 0 12px;
		background: #baa8d1;
	}
	.change-peaks {
		flex-wrap: wrap;
		column-gap: 18px;
		row-gap: 0;
	}
	.change-peaks button {
		display: inline-flex;
		flex-wrap: wrap;
		align-items: baseline;
		gap: 0 4px;
		min-height: 32px;
		padding: 5px 0;
		text-align: left;
		color: var(--muted);
		font: inherit;
	}
	.change-peaks button span:first-child { color: var(--ink); border-bottom: 1px solid #5f546b; }
	.change-peaks button::after { content: '↗'; color: #b8aaca; }
	.nearby-line { color: var(--ink); overflow: hidden; white-space: nowrap; text-overflow: ellipsis; max-width: min(28ch, 100%); }
	.change-peaks button b {
		color: #cdbde0;
		font-weight: 550;
		font-variant-numeric: tabular-nums;
	}
	.change-peaks button:hover, .change-peaks button:focus-visible { text-decoration: underline; text-underline-offset: 3px; }
	.group-reading { color: var(--muted); }
	@media (max-width: 700px) {
		.change-summary { padding-top: 8px; }
		.change-peaks { column-gap: 12px; }
	}
</style>
