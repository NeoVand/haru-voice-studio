<script lang="ts">
	import { onMount } from 'svelte';
	import { asset, resolve } from '$app/paths';
	import { VoiceSession, initialSession, type SessionSnapshot } from '#lib/haru/session.ts';
	import { defaultSettings, normalizeSettings, type HaruSettings } from '#lib/haru/settings.ts';
	import type { VoiceReference } from '#lib/haru/audio.ts';
	import type { HaruTrace } from '#lib/haru/trace.ts';
	import { PAD, EOP, EOS } from '#lib/haru/sampling.ts';
	import referenceTrace from '#lib/studio/reference-trace.json';
	import referenceWave from '#lib/studio/reference-wave.json';
	import type { FieldStream } from '#lib/studio/activation-field.ts';
	import ActivationField from '#lib/studio/ActivationField.svelte';
	import Icon from '#lib/studio/Icon.svelte';
	import SessionSettings from '#lib/studio/SessionSettings.svelte';
	import '#lib/studio/studio.css';

	const recordedFrames: HaruTrace[] = referenceTrace;
	const speechTokens = recordedFrames.filter(
		({ tokenId }) => tokenId !== PAD && tokenId !== EOP && tokenId !== EOS
	);
	const phrases: { first: number; last: number; text: string; tokens: HaruTrace[] }[] = [];
	for (const token of speechTokens) {
		const previous = phrases.at(-1);
		if (previous && token.frame === previous.last + 1) {
			previous.tokens.push(token);
			previous.text += token.token;
			previous.last = token.frame;
		} else phrases.push({ first: token.frame, last: token.frame, text: token.token, tokens: [token] });
	}
	const frameRate = 7.5;
	const greetingStart = Math.max(1, (speechTokens[0]?.frame ?? 1) - 2);
	const initialExampleFrame =
		recordedFrames.find(
			(frame) =>
				frame.frame >= recordedFrames.length / 2 &&
				frame.outputRms > 0.1 &&
				frame.tokenId !== PAD &&
				frame.tokenId !== EOP
		)?.frame ?? 1;
	let playhead = $state(initialExampleFrame);
	let firstPlayback = true;
	let example = $state(true);
	let isPlaying = $state(false);
	let playbackMessage = $state('');
	let inspectedFrame = $state<number | null>(null);
	let heldSessionFrame = $state<number | null>(null);
	let demoAudio: HTMLAudioElement | undefined;
	let animation = 0;
	let settings = $state<HaruSettings>(defaultSettings());
	let reference = $state.raw<VoiceReference | null>(null);
	let draftSettings = $state<HaruSettings>(defaultSettings());
	let draftReference = $state.raw<VoiceReference | null>(null);
	let dialogOpen = $state(false);
	let transcriptOpen = $state(false);
	let session = $state.raw<VoiceSession>();
	let snapshot = $state.raw<SessionSnapshot>(initialSession);
	let history = $state.raw<HaruTrace[]>([]);
	let elapsed = $state(0);
	let outputMuted = $state(false);
	let startedAt = 0;
	let mode = $state<FieldStream>('outputLatent');
	let exampleMuted = $state(false);
	const modes = [
		{
			key: 'outputLatent',
			label: 'Voice',
			tone: '#d6ba8d',
			detail: 'Speech-head output. Each frame contains 64 continuous values.'
		},
		{
			key: 'inputLatent',
			label: 'Microphone',
			tone: '#84bca9',
			detail: 'Speech codec representation of each microphone frame.'
		},
		{
			key: 'hidden',
			label: 'Hidden state',
			tone: '#b1a4cf',
			detail: 'Final hidden state. Each of 64 groups shows the RMS of 40 features, sampled every third frame.'
		}
	] as const;

	const transcriptSectionId = $props.id();
	let busy = $derived(snapshot.phase === 'loading' || snapshot.phase === 'connecting');
	let live = $derived(snapshot.phase === 'live');
	let recorded = $derived(example);
	let transcriptText = $derived(
		recorded
			? phrases
					.map((phrase) => phrase.text)
					.join('')
					.trim()
			: snapshot.transcript.trim()
	);
	let ended = $derived(!live && !busy && !recorded && history.length > 0);
	let sourceFrames = $derived(recorded ? recordedFrames : history);
	let playheadFrame = $derived(
		recorded ? playhead : ended ? (heldSessionFrame ?? history.at(-1)?.frame) : undefined
	);
	let activeFrameNumber = $derived(inspectedFrame ?? playheadFrame);
	let lastFrame = $derived(
		(activeFrameNumber === undefined
			? undefined
			: sourceFrames.find((row) => row.frame === activeFrameNumber)) ?? sourceFrames.at(-1)
	);
	let cursor = $derived(lastFrame?.frame ?? 0);
	let rangePosition = $derived(
		sourceFrames.length > 1 && playheadFrame !== undefined
			? (100 * (playheadFrame - sourceFrames[0].frame)) / (sourceFrames.at(-1)!.frame - sourceFrames[0].frame)
			: 0
	);
	let selectedFrames = $derived(sourceFrames.filter((row) => row.frame <= cursor).slice(-64));
	let sourceLabel = $derived(recorded ? 'Recorded trace' : live ? 'Live trace' : 'Session trace');
	let clock = $derived(
		`${String(Math.floor(elapsed / 60)).padStart(2, '0')}:${String(elapsed % 60).padStart(2, '0')}`
	);
	let sessionLabel = $derived(
		live
			? snapshot.muted
				? 'Microphone muted'
				: 'On air'
			: busy
				? 'Connecting'
				: snapshot.phase === 'error'
					? 'Interrupted'
					: snapshot.status === 'Session ended'
						? 'Ended'
						: 'Standby'
	);
	let actionLabel = $derived(
		live ? 'End session' : busy ? 'Cancel' : snapshot.phase === 'error' ? 'Try again' : 'Start session'
	);
	let previewWhileWaiting = $derived(!sourceFrames.length && !live);
	let sampleSource = $derived(previewWhileWaiting ? recordedFrames : sourceFrames);
	let signals = $derived(modes.map((item) => ({ ...item, ...signalHistory(sampleSource, item.key) })));
	let signalCount = $derived(signals.filter((signal) => signal.points.length).length);
	let signalFrame = $derived(
		inspectedFrame ??
			(previewWhileWaiting ? initialExampleFrame : playheadFrame) ??
			sampleSource.at(-1)?.frame ??
			0
	);

	/** Each sparkline follows the frame's RMS across its 64 values, on its own scale. */
	function signalHistory(frames: HaruTrace[], key: FieldStream) {
		const samples: { frame: number; energy: number }[] = [];
		for (const frame of frames) {
			const values = frame[key];
			if (!values?.length) continue;
			const energy = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length);
			samples.push({ frame: frame.frame, energy });
		}
		const start = frames[0]?.frame ?? 0;
		const duration = Math.max(1, (frames.at(-1)?.frame ?? 0) - start);
		const energies = samples.map((sample) => sample.energy);
		const low = Math.min(...energies),
			high = Math.max(...energies);
		const points = samples.map((sample) => ({
			frame: sample.frame,
			x: 1 + (94 * (sample.frame - start)) / duration,
			y: high > low ? 14 - (11 * (sample.energy - low)) / (high - low) : 8.5
		}));
		const path = points.map((p, i) => (i ? 'L' : 'M') + p.x.toFixed(2) + ' ' + p.y.toFixed(2)).join(' ');
		return { points, path };
	}
	// The bundled waveform is the RMS of each 1/30-second window of the example audio.
	let waveValues = $derived(recorded ? referenceWave : sourceFrames.map((frame) => frame.outputRms));
	let timelineWave = $derived(
		waveValues
			.map((value, i) => {
				const height = 0.38 + Math.min(1, value / 0.25) ** 0.64 * 14;
				return `M${i * 4 + 2},${(16 - height).toFixed(2)}v${(height * 2).toFixed(2)}`;
			})
			.join(' ')
	);
	let description = $derived(
		snapshot.phase === 'error'
			? snapshot.error || snapshot.status
			: busy
				? snapshot.status
				: live
					? snapshot.status === 'GPU is catching up'
						? snapshot.status
						: snapshot.muted
							? 'Unmute your microphone to speak.'
							: 'Haru is listening and can respond while you speak.'
					: 'A two-way voice conversation, running on your device.'
	);
	let sessionToken = $derived(lastFrame?.token || '—');
	let stepMs = $derived(lastFrame?.stepMs);
	const channels = [
		{ key: 'inputRms', label: 'Microphone' },
		{ key: 'outputRms', label: 'Haru' }
	] as const;
	let channelReadouts = $derived(
		channels.map(({ key, label }) => {
			const values = selectedFrames.map((frame) => frame[key]);
			const sample = lastFrame?.[key];
			const db = sample == null ? null : sample <= 0 ? -Infinity : 20 * Math.log10(sample);
			const points = values
				.map((sample, i) => {
					const magnitude =
						sample && sample > 0 ? Math.max(0, Math.min(1, (20 * Math.log10(sample) + 60) / 60)) : 0;
					const x = (64 - values.length + i) * 2 + 1;
					return `M${x},20v-${(magnitude * 17 + 0.5).toFixed(2)}`;
				})
				.join(' ');
			return { key, label, points, value: db === null ? '—' : Number.isFinite(db) ? db.toFixed(0) : '−∞' };
		})
	);

	onMount(() => {
		try {
			const saved = localStorage.getItem('haru-studio-settings');
			if (saved) settings = normalizeSettings(JSON.parse(saved));
		} catch {
			/* Browser storage is optional. */
		}
		session = new VoiceSession((next) => {
			if (next.phase === 'live' && snapshot.phase !== 'live') startedAt = Date.now();
			if (startedAt) elapsed = Math.floor((Date.now() - startedAt) / 1000);
			if (next.phase !== 'live') startedAt = 0;
			if (next.trace && next.trace !== snapshot.trace) history = [...history.slice(-95), next.trace];
			snapshot = next;
		});
		return () => {
			pauseExample();
			session?.dispose();
		};
	});

	function openSettings() {
		draftSettings = normalizeSettings($state.snapshot(settings));
		draftReference = reference;
		dialogOpen = true;
	}

	function saveSettings() {
		settings = normalizeSettings($state.snapshot(draftSettings));
		reference = draftReference;
		try {
			localStorage.setItem('haru-studio-settings', JSON.stringify(settings));
		} catch {
			/* The settings still apply for this visit. */
		}
		dialogOpen = false;
	}

	function connectAudio(node: HTMLAudioElement) {
		demoAudio = node;
		return () => {
			node.pause();
			cancelAnimationFrame(animation);
			demoAudio = undefined;
		};
	}

	function pauseExample() {
		cancelAnimationFrame(animation);
		demoAudio?.pause();
		isPlaying = false;
	}

	function followAudio() {
		if (!demoAudio || demoAudio.paused) return;
		playhead = Math.min(recordedFrames.length, Math.floor(demoAudio.currentTime * frameRate) + 1);
		animation = requestAnimationFrame(followAudio);
	}

	async function toggleExample() {
		if (isPlaying) {
			pauseExample();
			return;
		}
		if (!demoAudio || !recordedFrames.length) return;
		if (firstPlayback || demoAudio.ended) {
			playhead = greetingStart;
			demoAudio.currentTime = (greetingStart - 1) / frameRate;
			firstPlayback = false;
		}
		playbackMessage = '';
		inspectedFrame = null;
		try {
			await demoAudio.play();
		} catch {
			playbackMessage = 'Audio playback is unavailable. Drag the timeline to inspect the trace.';
		}
	}

	function scrub(value: number) {
		inspectedFrame = null;
		if (recorded) {
			firstPlayback = false;
			playhead = value;
			if (demoAudio) demoAudio.currentTime = (value - 1) / frameRate;
		} else heldSessionFrame = value;
	}

	function timecode(frame: number) {
		const seconds = Math.floor(Math.max(frame, 0) / frameRate);
		return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
	}

	function selectMode(next: FieldStream) {
		inspectedFrame = null;
		mode = next;
	}

	function toggleExampleVolume() {
		exampleMuted = !exampleMuted;
		if (demoAudio) demoAudio.muted = exampleMuted;
	}

	function mainAction() {
		if (!session) return;
		if (busy || live) {
			session.stop();
			return;
		}
		pauseExample();
		example = false;
		inspectedFrame = null;
		heldSessionFrame = null;
		history = [];
		elapsed = 0;
		outputMuted = false;
		session.setVolume(1);
		void session.start($state.snapshot(settings), reference);
	}

	function toggleOutput() {
		outputMuted = !outputMuted;
		session?.setVolume(outputMuted ? 0 : 1);
	}

	function showTranscript(dialog: HTMLDialogElement) {
		dialog.showModal();
	}

	function returnToStudio() {
		window.scrollTo({ top: 0 });
	}

	function downloadTranscript() {
		const url = URL.createObjectURL(new Blob([transcriptText], { type: 'text/plain;charset=utf-8' }));
		const link = document.createElement('a');
		link.href = url;
		link.download = 'haru-transcript.txt';
		link.click();
		setTimeout(() => URL.revokeObjectURL(url), 1000);
	}
</script>

<svelte:head>
	<title>Haru — Local voice studio</title>
	<meta
		name="description"
		content="Explore Haru’s speech and hidden states as you talk. A full-duplex voice instrument running locally in your browser."
	/>
	<meta name="theme-color" content="#0b1217" />
</svelte:head>

<main class="studio">
	<header class="brandbar">
		<h1>
			<a
				href={resolve('/')}
				class="wordmark"
				aria-label="Haru home"
				onclick={(event) => {
					event.preventDefault();
					returnToStudio();
				}}
			>
				<Icon name="studio" size={22} /> Haru
			</a>
		</h1>
		<button
			type="button"
			class="settings-button"
			disabled={!session || busy || live}
			title={busy || live ? 'End the session to change settings' : 'Configure your session'}
			onclick={openSettings}
		>
			<Icon name="gear" size={15} /> Settings
		</button>
	</header>

	<section class="stage" aria-label="Voice, microphone and hidden-state activation sculpture">
		<ActivationField
			history={sampleSource}
			recorded={recorded || previewWhileWaiting}
			playhead={previewWhileWaiting ? initialExampleFrame : playheadFrame}
			{mode}
			oninspect={(frame: number | null) => {
				inspectedFrame = frame;
			}}
		/>
	</section>

	<div class="console">
		<div class="controls">
			<div class="session-control">
				<button
					type="button"
					class="call-button"
					aria-label={actionLabel}
					disabled={!session}
					onclick={mainAction}
				>
					<span class={['call-disc', { live, busy }]}>
						<Icon name={live || busy ? 'stop' : 'mic'} size={21} />
					</span>
					<span>{actionLabel}</span>
				</button>
				<span class="call-note">
					{#if busy || live}{sessionLabel} · {clock}{:else if ended}Session ended · {clock}{:else}7.1 GB first
						download{/if}
				</span>
			</div>
			<div class="streams" role="group" aria-label="Focus signal">
				{#each signals as signal (signal.key)}
					{@const reading = signal.points.findLast((point) => point.frame <= signalFrame)}
					<button
						type="button"
						class="stream"
						style:--signal={signal.tone}
						aria-label={signal.label}
						aria-pressed={mode === signal.key}
						disabled={!signal.points.length}
						title={signal.points.length
							? 'Inspect ' + signal.label.toLowerCase() + ' while all signals stay visible. ' + signal.detail
							: 'Waiting for ' + signal.label.toLowerCase() + ' measurements.'}
						onclick={() => selectMode(signal.key)}
					>
						<span class="signal-name"><i aria-hidden="true"></i>{signal.label}</span>
						{#if signal.points.length}
							<svg viewBox="0 0 96 17" preserveAspectRatio="none" aria-hidden="true">
								<path d={signal.path} />
								{#if reading}<circle cx={reading.x} cy={reading.y} r="1.8" />{/if}
							</svg>
						{:else}
							<span class="awaiting-signal">Waiting</span>
						{/if}
					</button>
				{/each}
			</div>
		</div>
		{#if (recorded || ended) && sourceFrames.length}
			<div class="tape-row">
				{#if recorded}
					<button
						type="button"
						class="play-example"
						disabled={!session}
						onclick={toggleExample}
						aria-label={isPlaying ? 'Pause example reply' : 'Play example reply'}
						title={isPlaying ? 'Pause example reply' : 'Play example reply'}
					>
						<Icon name={isPlaying ? 'pause' : 'play'} size={17} />
						<span>Example reply</span>
					</button>
				{:else}
					<span class="trace-name">Session trace</span>
				{/if}
				<div class="waveform" style:--position={rangePosition + '%'}>
					<svg viewBox={'0 0 ' + waveValues.length * 4 + ' 32'} preserveAspectRatio="none" aria-hidden="true">
						<path d={timelineWave} />
					</svg>
					<i class="playhead" aria-hidden="true"></i>
					<input
						type="range"
						disabled={!session}
						min={sourceFrames[0].frame}
						max={sourceFrames.at(-1)!.frame}
						step="1"
						value={playheadFrame}
						aria-label={recorded ? 'Example trace position' : 'Session trace position'}
						aria-valuetext={'Frame ' + playheadFrame}
						oninput={(e) => scrub(e.currentTarget.valueAsNumber)}
					/>
				</div>
				<span class="time">
					{timecode((playheadFrame ?? 1) - 1)} <span>/</span>
					{timecode(sourceFrames.at(-1)!.frame)}
				</span>
				{#if recorded}
					<button
						type="button"
						class="tape-button"
						aria-pressed={exampleMuted}
						aria-label={exampleMuted ? 'Unmute example' : 'Mute example'}
						title={exampleMuted ? 'Unmute example' : 'Mute example'}
						onclick={toggleExampleVolume}
					>
						<Icon name={exampleMuted ? 'volume-off' : 'volume'} size={17} />
					</button>
				{/if}
			</div>
			{#if playbackMessage}<p class="deck-status" role="status">{playbackMessage}</p>{/if}
		{:else}
			<div class="deck-row status-row">
				<span class="deck-label">{live ? 'On air' : busy ? 'Loading' : 'Session'}</span>
				<div class="status-controls">
					<p class="deck-status" role={snapshot.phase === 'error' ? 'alert' : 'status'}>{description}</p>
					{#if live}<button
							class="tape-button"
							type="button"
							title={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'}
							aria-label={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'}
							aria-pressed={snapshot.muted}
							onclick={() => session?.setMuted(!snapshot.muted)}
						>
							<Icon name={snapshot.muted ? 'mic-off' : 'mic'} size={20} />
						</button><button
							class="tape-button"
							type="button"
							title={outputMuted ? 'Unmute Haru' : 'Mute Haru'}
							aria-label={outputMuted ? 'Unmute Haru' : 'Mute Haru'}
							aria-pressed={outputMuted}
							onclick={toggleOutput}
						>
							<Icon name={outputMuted ? 'volume-off' : 'volume'} size={20} />
						</button>{/if}
					{#if busy && snapshot.progress !== null}<progress
							max="1"
							value={snapshot.progress}
							aria-label="Model loading progress"
						></progress>{/if}
				</div>
			</div>
		{/if}

		<div class="transcript-section" aria-label="Session transcript" id={transcriptSectionId} tabindex="-1">
			<div class="transcript-body">
				{#if recorded}<p class="recorded-words">
						{#each phrases as phrase, i (phrase.first)}{i ? ' ' : ''}<button
								class="phrase"
								type="button"
								disabled={!session}
								title={'Go to frame ' + phrase.first}
								aria-label={'Go to “' + phrase.text.trim() + '”'}
								onclick={() => scrub(phrase.first)}
							>
								{#each phrase.tokens as item (item.frame)}<span
										class={{ current: item.frame === cursor, upcoming: item.frame > cursor }}
									>
										{item.frame === phrase.first ? item.token.trimStart() : item.token}
									</span>{/each}
							</button>{/each}
					</p>
				{:else if snapshot.transcript.trim()}<p>{snapshot.transcript.trim()}</p>
					<button class="download" type="button" onclick={downloadTranscript}>
						<Icon name="download" size={15} /> Save transcript
					</button>
				{:else}<p class="empty">Haru’s words will appear here.</p>{/if}
			</div>
			<button
				type="button"
				class="transcript-trigger"
				aria-label="Transcript"
				title="View full transcript"
				onclick={() => {
					transcriptOpen = true;
				}}
			>
				<Icon name="transcript" size={17} />
			</button>
		</div>

		<details class="notes">
			<summary aria-label="Instrument notes">
				<span class="source">
					<i class={{ live }}></i>{previewWhileWaiting ? 'Recorded trace' : sourceLabel}
				</span>
				<span class="source-dims">
					{signalCount ? signalCount + (signalCount === 1 ? ' signal' : ' signals') : 'Awaiting signals'}
				</span>

				<span class="summary-label">Instrument notes <Icon name="chevron" size={13} /></span>
			</summary>
			<div class="notes-content">
				<p class="field-guide">
					Voice, microphone, and hidden-state strands share one timeline. Choose a signal to inspect its
					measured values. Each miniature trace shows that signal’s RMS on its own scale. Hidden-state
					channels summarize 40 features each.
				</p>
				<div>
					<h2>
						{inspectedFrame !== null ? 'Inspected frame' : recorded ? 'Example frame' : 'Session frame'}
					</h2>
					<dl class="frame-data">
						<div>
							<dt>Frame</dt>
							<dd>{lastFrame?.frame ?? '—'}</dd>
						</div>
						<div>
							<dt>Step time</dt>
							<dd>{stepMs == null ? '—' : Math.round(stepMs) + ' ms'}</dd>
						</div>
						<div>
							<dt>Token</dt>
							<dd class="token" title={lastFrame ? `Token ${lastFrame.tokenId}` : undefined}>
								{sessionToken}
							</dd>
						</div>
					</dl>
				</div>
				<div>
					<h2>Duplex channels</h2>
					{#each channelReadouts as channel (channel.key)}<div class="channel-row">
							<span>{channel.label}</span><svg
								viewBox="0 0 128 23"
								preserveAspectRatio="none"
								aria-hidden="true"
							>
								<path d={channel.points} />
							</svg><span>{channel.value} dBFS</span>
						</div>{/each}
				</div>
				<div>
					<h2>Haru-4B</h2>
					<p>24 kHz audio, 7.5 frames per second. Microphone audio and inference stay on your device.</p>
					<a href="https://huggingface.co/higurashi-ai/Haru-4B" target="_blank" rel="noreferrer">
						Model card <Icon name="arrow-up-right" size={12} />
					</a>
				</div>
			</div>
		</details>
	</div>
</main>

{#if transcriptOpen}
	<dialog
		class="transcript-dialog"
		aria-labelledby="transcript-title"
		{@attach showTranscript}
		onclose={() => {
			transcriptOpen = false;
		}}
	>
		<header>
			<div>
				<h2 id="transcript-title">Transcript</h2>
				<p>{recorded ? 'Recorded example' : 'Your session'}</p>
			</div>
			<button
				type="button"
				aria-label="Close transcript"
				onclick={() => {
					transcriptOpen = false;
				}}
			>
				<Icon name="close" size={19} />
			</button>
		</header>
		<p class="reading">{transcriptText || 'Haru’s words will appear here.'}</p>
		{#if transcriptText}<button type="button" class="download" onclick={downloadTranscript}>
				<Icon name="download" size={15} /> Save transcript
			</button>{/if}
	</dialog>
{/if}

<audio
	src={asset('haru-example.mp3')}
	preload="none"
	{@attach connectAudio}
	onplay={() => {
		isPlaying = true;
		cancelAnimationFrame(animation);
		followAudio();
	}}
	onpause={() => {
		isPlaying = false;
		cancelAnimationFrame(animation);
	}}
	onended={() => {
		playhead = recordedFrames.length;
	}}
></audio>
{#if dialogOpen}<SessionSettings
		bind:settings={draftSettings}
		bind:reference={draftReference}
		onsave={saveSettings}
		oncancel={() => {
			dialogOpen = false;
		}}
	/>{/if}
