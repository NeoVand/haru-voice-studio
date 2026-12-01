<script lang="ts">
	import { onMount } from 'svelte';
	import { asset, resolve } from '$app/paths';
	import { VoiceSession, initialSession, type SessionSnapshot } from '#lib/haru/session.ts';
	import { defaultSettings, normalizeSettings, type HaruSettings } from '#lib/haru/settings.ts';
	import type { VoiceReference } from '#lib/haru/audio.ts';
	import type { HaruTrace } from '#lib/haru/trace.ts';
	import { PAD, EOP } from '#lib/haru/sampling.ts';
	import { Transcript, transcriptTime, type TranscriptLine } from '#lib/studio/transcript.ts';
	import referenceTrace from '#lib/studio/reference-trace.json';
	import ConversationScore from '#lib/studio/ConversationScore.svelte';
	import Icon from '#lib/studio/Icon.svelte';
	import SessionSettings from '#lib/studio/SessionSettings.svelte';
	import '#lib/studio/studio.css';

	const recordedFrames: HaruTrace[] = referenceTrace;
	const exampleLog = new Transcript();
	for (const frame of recordedFrames) exampleLog.append(frame.frame, frame.tokenId, frame.token);
	const phraseMarkers = exampleLog.lines
		.filter((_, i, lines) => i === 0 || i === lines.length - 1)
		.map((line) => ({
			frame: line.first,
			label: line.text.split(/[^\p{L}\p{N}’']+/u)[0],
			text: line.text
		}));
	const frameRate = 7.5;
	const greetingStart = Math.max(1, (exampleLog.lines[0]?.first ?? 1) - 2);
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
	let scoreView = $state.raw<{ clearReading: () => void }>();
	let example = $state(true);
	let isPlaying = $state(false);
	let playbackMessage = $state('');
	let inspectedTrace = $state.raw<HaruTrace | null>(null);
	let heldSessionFrame = $state<number | null>(null);
	let demoAudio: HTMLAudioElement | undefined;
	let audioTick: ReturnType<typeof setTimeout>;
	let settings = $state<HaruSettings>(defaultSettings());
	let reference = $state.raw<VoiceReference | null>(null);
	let draftSettings = $state<HaruSettings>(defaultSettings());
	let draftReference = $state.raw<VoiceReference | null>(null);
	let dialogOpen = $state(false);
	let transcriptOpen = $state(false);
	let detailsOpen = $state(false);
	const previewSize = 16;
	const pageSize = 36;
	let book = new Transcript();
	let preview = $state.raw<TranscriptLine[]>([]);
	let archive = $state.raw<TranscriptLine[]>([]);
	let pageIndex = $state(0);
	let pageCount = $state(1);
	let readingPast = $state(false);
	let previewBox: HTMLElement | undefined;
	let archiveBox: HTMLElement | undefined;
	let session = $state.raw<VoiceSession>();
	let snapshot = $state.raw<SessionSnapshot>(initialSession);
	let history = $state.raw<HaruTrace[]>([]);
	let elapsed = $state(0);
	let outputMuted = $state(false);
	let startedAt = 0;
	let exampleMuted = $state(false);
	let busy = $derived(snapshot.phase === 'loading' || snapshot.phase === 'connecting');
	let live = $derived(snapshot.phase === 'live');
	let recorded = $derived(example);
	let visibleLines = $derived(recorded ? exampleLog.lines : preview);
	let ended = $derived(!live && !busy && !recorded && history.length > 0);
	let sourceFrames = $derived(recorded ? recordedFrames : history);
	let playheadFrame = $derived(
		recorded ? playhead : ended ? (heldSessionFrame ?? history.at(-1)?.frame) : undefined
	);

	let lastFrame = $derived(
		inspectedTrace ??
			(playheadFrame === undefined ? undefined : sourceFrames[playheadFrame - (sourceFrames[0]?.frame ?? 1)]) ??
			sourceFrames.at(-1)
	);
	let cursor = $derived(lastFrame?.frame ?? 0);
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
			if (next.trace && next.trace !== snapshot.trace) {
				const trace = next.trace;
				history = history.length < 96 ? [...history, trace] : [...history.slice(1), trace];
				if (book.append(trace.frame, trace.tokenId, next.textDelta)) refreshTranscript();
			}
			snapshot = next;
		});
		return () => {
			pauseExample();
			session?.dispose();
		};
	});

	function attachPreview(node: HTMLElement) {
		previewBox = node;
		return () => { previewBox = undefined; };
	}

	function attachArchive(node: HTMLElement) {
		archiveBox = node;
		return () => { archiveBox = undefined; };
	}

	function refreshTranscript() {
		if (!readingPast) preview = book.lines.slice(-previewSize);
		if (transcriptOpen) refreshArchive();
	}

	function onPreviewScroll() {
		if (recorded || busy || !previewBox) return;
		// A reversed scroll container keeps a zero offset at the newest line, including
		// when words wrap. Freeze the visible entries while someone reads earlier lines.
		const away = Math.abs(previewBox.scrollTop) > 5;
		if (away !== readingPast) {
			readingPast = away;
			if (!away) preview = book.lines.slice(-previewSize);
		}
	}

	function followLatest() {
		readingPast = false;
		preview = book.lines.slice(-previewSize);
		if (previewBox) previewBox.scrollTop = 0;
	}

	function refreshArchive() {
		const lines = (recorded ? exampleLog : book).lines;
		pageCount = Math.max(1, Math.ceil(lines.length / pageSize));
		const start = pageIndex * pageSize;
		if (archive.length < pageSize || start + pageSize >= lines.length) {
			archive = lines.slice(start, start + pageSize);
		}
	}

	function showPage(index: number) {
		const lines = (recorded ? exampleLog : book).lines;
		pageIndex = index;
		pageCount = Math.max(1, Math.ceil(lines.length / pageSize));
		archive = lines.slice(index * pageSize, (index + 1) * pageSize);
		if (archiveBox) archiveBox.scrollTop = 0;
	}

	function openTranscript() {
		showPage(0);
		transcriptOpen = true;
	}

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
			clearTimeout(audioTick);
			demoAudio = undefined;
		};
	}

	function pauseExample() {
		clearTimeout(audioTick);
		demoAudio?.pause();
		isPlaying = false;
	}

	function followAudio() {
		if (!demoAudio || demoAudio.paused) return;
		playhead = Math.min(recordedFrames.length, Math.floor(demoAudio.currentTime * frameRate) + 1);
		const next = (Math.floor(demoAudio.currentTime * frameRate) + 1) / frameRate;
		audioTick = setTimeout(followAudio, Math.max(20, (next - demoAudio.currentTime) * 1000 + 5));
	}

	async function toggleExample() {
		scoreView?.clearReading();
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
		inspectedTrace = null;
		try {
			await demoAudio.play();
		} catch {
			playbackMessage = 'Audio playback is unavailable. Drag the timeline to inspect the trace.';
		}
	}

	function scrub(value: number) {
		scoreView?.clearReading();
		inspectedTrace = null;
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

	function returnToExample() {
		inspectedTrace = null;
		playhead = initialExampleFrame;
		firstPlayback = true;
		example = true;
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
		scoreView?.clearReading();
		example = false;
		inspectedTrace = null;
		heldSessionFrame = null;
		history = [];
		book = new Transcript();
		preview = [];
		readingPast = false;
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
		const url = URL.createObjectURL(new Blob([(recorded ? exampleLog : book).toText()], { type: 'text/plain;charset=utf-8' }));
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
	<meta name="theme-color" content="#0b1315" />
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
		<span class="brand-context">Local voice studio</span>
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

	<div class="workspace">
		<section class="conversation" aria-label="Conversation">
			<div class="transcript-caption">
				<h2>Haru’s transcript</h2>
				<span class={['status-light', { live }]}></span>
				<span>{recorded ? 'Recorded example' : live ? 'Live' : ended ? 'Session ended' : 'Session'}</span>
				{#if readingPast && !recorded}
					<button class="follow-latest" type="button" onclick={followLatest}>Latest ↓</button>
				{/if}
				<button type="button" class="transcript-trigger" aria-label="Transcript" title="Open full transcript" onclick={openTranscript}>
					<Icon name="transcript" size={15} /> View all
				</button>
			</div>
			<!-- svelte-ignore a11y_no_noninteractive_tabindex (The scrollable live log needs a keyboard entry point.) -->
			<section
				tabindex={recorded ? undefined : 0}
				class={['transcript-body', { 'live-log': !recorded }]}
				aria-label="Transcript entries"
				{@attach attachPreview}
				onscroll={onPreviewScroll}
			>
				{#if visibleLines.length}
					<ol class="transcript-lines">
						{#each visibleLines as line (line.first)}
							<li class={['transcript-row', { current: recorded && cursor >= line.first && cursor <= line.last }]}>
								<time datetime={'PT' + ((line.first - 1) / frameRate).toFixed(3) + 'S'}>{transcriptTime(line.first)}</time>
								{#if recorded}
									<button class="phrase" type="button" disabled={!session} aria-label={'Go to “' + line.text + '”'} onclick={() => scrub(line.first)}>{line.text}</button>
								{:else}
									<span class="words">{line.text}</span>
								{/if}
							</li>
						{/each}
					</ol>
				{:else}
					<p class="empty">{live ? 'Listening for Haru’s first words…' : busy ? 'Preparing your conversation…' : 'Haru’s words will appear here.'}</p>
				{/if}
			</section>
			<div class="controls">
				<div class="call-group">
					<button
						type="button"
						class="call-button"
						aria-label={actionLabel}
						disabled={!session}
						onclick={mainAction}
					>
						<Icon name={live || busy ? 'stop' : 'mic'} size={19} />
						{actionLabel}
					</button>
					<span class="call-note">
						{#if busy || live}
							{sessionLabel} · {clock}
						{:else if ended}
							Session ended · {clock}
						{:else if import.meta.env.VITE_HARU_MODEL_BASE_URL}
							{settings.compactCodec ? '5.44' : '6.03'} GB first download
						{:else}
							Local model
						{/if}
					</span>
				</div>
				<div class="playback-group">
					{#if recorded}
						<button
							type="button"
							class="play-example"
							disabled={!session}
							onclick={toggleExample}
							aria-label={isPlaying ? 'Pause example reply' : 'Play example reply'}
						>
							<Icon name={isPlaying ? 'pause' : 'play'} size={15} />
							{isPlaying ? 'Pause example' : 'Play example'}
						</button>
						<span class="transport-time">
							{timecode(playhead - 1)}
							<span class="total-time"><i>/</i> {timecode(recordedFrames.length)}</span>
						</span>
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
					{:else if live}
						<button
							type="button"
							class="tape-button"
							aria-pressed={snapshot.muted}
							aria-label={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'}
							title={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'}
							onclick={() => session?.setMuted(!snapshot.muted)}
						>
							<Icon name={snapshot.muted ? 'mic-off' : 'mic'} size={18} />
						</button>
						<button
							type="button"
							class="tape-button"
							aria-pressed={outputMuted}
							aria-label={outputMuted ? 'Unmute Haru' : 'Mute Haru'}
							title={outputMuted ? 'Unmute Haru' : 'Mute Haru'}
							onclick={toggleOutput}
						>
							<Icon name={outputMuted ? 'volume-off' : 'volume'} size={18} />
						</button>
					{:else if !busy}
						<button type="button" class="play-example" onclick={returnToExample}>
							<Icon name="play" size={15} /> Return to example
						</button>
					{/if}
				</div>
			</div>
			{#if playbackMessage && recorded}<p class="deck-status" role="status">{playbackMessage}</p>{/if}
			{#if !recorded && (busy || live || snapshot.phase === 'error')}
				<div class="status-controls">
					<p class="deck-status" role={snapshot.phase === 'error' ? 'alert' : 'status'}>{description}</p>
					{#if busy && snapshot.progress !== null}<progress
							max="1"
							value={snapshot.progress}
							aria-label="Model loading progress"
						></progress>{/if}
				</div>
			{/if}
		</section>

		{#key recorded}
			<ConversationScore
				bind:this={scoreView}
				history={sourceFrames}
				transcriptAt={(frame: number) => (recorded ? exampleLog : book).near(frame)}
				markers={recorded ? phraseMarkers : []}
				playhead={playheadFrame}
				{recorded}
				{live}
				canScrub={!!session && (recorded || ended)}
				onscrub={scrub}
				oninspect={(trace: HaruTrace | null) => {
					inspectedTrace = trace;
				}}
			/>
		{/key}

		<details class="notes" bind:open={detailsOpen}>
			<summary><Icon name="sliders" size={15} /> Session details <Icon name="chevron" size={13} /></summary>
			{#if detailsOpen}
				<div class="notes-content">
					<p class="score-method">
						The audio lanes share a linear RMS scale, with up to sixteen 8.33 ms measurements per model frame.
						State change compares the strengths of 64 groups in the final hidden layer at 0.4-second intervals.
					</p>
					<div>
						<h2>
							{inspectedTrace !== null ? 'Inspected frame' : recorded ? 'Example frame' : 'Session frame'}
						</h2>
						<dl class="frame-data">
							<div>
								<dt>Frame</dt>
								<dd>{lastFrame?.frame ?? '—'}</dd>
							</div>
							<div>
								<dt>Inference / frame budget</dt>
								<dd>{stepMs == null ? '—' : Math.round(stepMs) + ' ms'} / 133 ms</dd>
							</div>
							<div>
								<dt>Token</dt>
								<dd class="token" title={lastFrame ? 'Token ' + lastFrame.tokenId : undefined}>
									{sessionToken}
								</dd>
							</div>
						</dl>
					</div>
					<div>
						<h2>Audio playback</h2>
						{#if !recorded && snapshot.playback}
							<dl class="frame-data">
								<div>
									<dt>Buffer</dt>
									<dd>{Math.round(snapshot.playback.bufferMs)} ms</dd>
								</div>
								<div>
									<dt>Gaps</dt>
									<dd>{snapshot.playback.gaps}</dd>
								</div>
								<div>
									<dt>Last gap</dt>
									<dd>{Math.round(snapshot.playback.lastGapMs)} ms</dd>
								</div>
							</dl>
						{:else}
							<p>
								{recorded
									? 'The example plays from a recording. Live sessions report buffer depth and playback gaps here.'
									: 'Playback measurements appear once the first audio frame is scheduled.'}
							</p>
						{/if}
					</div>
					<div>
						<h2>Haru-4B</h2>
						<p>24 kHz duplex audio, 7.5 model frames per second. Audio and inference stay on your device.</p>
						<a href="https://huggingface.co/higurashi-ai/Haru-4B" target="_blank" rel="noreferrer">
							Model card <Icon name="arrow-up-right" size={12} />
						</a>
					</div>
				</div>
			{/if}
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
		<!-- svelte-ignore a11y_no_noninteractive_tabindex (Keyboard readers can scroll this pane independently of the page controls.) -->
		<div class="reading" role="region" aria-label="Transcript page" tabindex="0" {@attach attachArchive}>
			{#if archive.length}
				<ol class="transcript-lines">
					{#each archive as line (line.first)}
						<li class="transcript-row"><time datetime={'PT' + ((line.first - 1) / frameRate).toFixed(3) + 'S'}>{transcriptTime(line.first)}</time><span class="words">{line.text}</span></li>
					{/each}
				</ol>
			{:else}
				<p class="empty">Haru’s words will appear here.</p>
			{/if}
		</div>
		{#if pageCount > 1}
			<nav class="transcript-pages" aria-label="Transcript pages">
				<button type="button" disabled={pageIndex === 0} onclick={() => showPage(pageIndex - 1)}>Previous</button>
				<span>Page {pageIndex + 1} of {pageCount}</span>
				<button type="button" disabled={pageIndex + 1 >= pageCount} onclick={() => showPage(pageIndex + 1)}>Next</button>
			</nav>
		{/if}
		{#if archive.length}<button type="button" class="download" onclick={downloadTranscript}>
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
		clearTimeout(audioTick);
		followAudio();
	}}
	onpause={() => {
		isPlaying = false;
		clearTimeout(audioTick);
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
