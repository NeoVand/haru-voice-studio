<script lang="ts">
	import type { HaruTrace } from '../haru/trace';
	import {
		makeScore,
		paintScore,
		scoreHit,
		scoreX,
		scoreTicks,
		scoreGroupY,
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
		oninspect
	}: {
		history: HaruTrace[];
		markers: { frame: number; label: string; text: string }[];
		playhead?: number;
		recorded: boolean;
		live: boolean;
		canScrub: boolean;
		onscrub: (frame: number) => void;
		oninspect: (trace: HaruTrace | null) => void;
	} = $props();

	const lanes = [
		{ key: 'outputRms', label: 'Voice', tone: '#e8ae86' },
		{ key: 'inputRms', label: 'Microphone', tone: '#91c6b3' },
		{ key: 'hidden', label: 'Hidden state', tone: '#b5a3cc' }
	] as const;
	const guide = $props.id();
	let focus = $state<ScoreSignal>('outputRms');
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
	let voiceLevel = $derived(scoreHit(score, readX, 1 / 6, 1, 1)?.value);
	let micLevel = $derived(scoreHit(score, readX, 1 / 2, 1, 1)?.value);
	let readLane = $derived(lanes.find((lane) => lane.key === (hit?.signal ?? focus))!);
	let vector = $derived(
		sample?.[
			readLane.key === 'hidden' ? 'hidden' : readLane.key === 'inputRms' ? 'inputLatent' : 'outputLatent'
		]
	);
	let channel = $derived(
		readLane.key === 'hidden' ? (hit?.group ?? 0) : (reading?.channel ?? peakIndex(vector))
	);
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

	function attachCanvas(canvas: HTMLCanvasElement) {
		function render() {
			size = canvas.clientWidth;
			paintScore(canvas, score);
		}
		const observer = new ResizeObserver(render);
		observer.observe(canvas);
		$effect(render);
		return () => observer.disconnect();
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
		reading = { frame: selection.frame, x, y, signal: selection.signal, channel: chosenChannel };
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
		const delta = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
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
		const y = focus === 'hidden' ? scoreGroupY(nextChannel) : readY;
		inspect(scoreX(score, frame), y, nextChannel);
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
						? '64 hidden-state groups. Brighter cells have higher RMS; blank columns are unsampled.'
						: lane.label + ' · shared audio scale ±' + score.rmsCeiling.toFixed(2) + ' RMS'}
					aria-pressed={focus === lane.key}
					onclick={() => choose(lane.key)}
				>
					<span class="lane-name">
						<svg viewBox="0 0 24 12" aria-hidden="true">
							<path
								d={lane.key === 'hidden'
									? 'M1 6c3-6 7-6 11 0s8 6 11 0M1 6c3 6 7 6 11 0s8-6 11 0'
									: lane.key === 'inputRms'
										? 'M1 6h3l2-2 2 5 2-8 2 10 3-8 2 5 2-2h4'
										: 'M1 6h4c2 0 3-5 5-5s3 10 5 10 3-5 5-5h3'}
							/>
						</svg>
						{lane.label}
					</span>
					<span class="lane-measure">
						{lane.key === 'hidden' ? '64 groups' : db(lane.key === 'outputRms' ? voiceLevel : micLevel)}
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
	<div class="score-readout">
		{#if hit}
			<output aria-live={keyboard ? 'polite' : 'off'}>
				<span class="frame-index">F{String(hit.frame).padStart(3, '0')}</span>
				<span>{hit.time.toFixed(2)} s</span>
				<span class="reading-signal">{readLane.label}</span>
				{#if hit.signal !== 'hidden'}<span>{db(hit.value)}</span>{/if}
				<span>
					{readLane.key === 'hidden' ? 'Group' : 'Latent'}
					{channel + 1} <b>{raw == null ? '—' : raw.toFixed(3).replace('-', '−')}</b>
				</span>
			</output>
			{#if frozen}<button type="button" class="unpin" onclick={clearReading}>Unpin</button>{/if}
		{/if}
		<span id={guide} class="inspect-guide">
			Point to inspect · click to pin<span class="sr-only">
				. Left and right arrows select a frame. Up and down select a channel. Escape releases the reading.
			</span>
		</span>
	</div>
</section>
