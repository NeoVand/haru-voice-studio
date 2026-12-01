<script lang="ts">
	import { onMount } from 'svelte';
	import { asset, resolve } from '$app/paths';
	import { VoiceSession, initialSession, type SessionSnapshot } from '#lib/haru/session.ts';
	import { defaultSettings, normalizeSettings, type HaruSettings } from '#lib/haru/settings.ts';
	import type { VoiceReference } from '#lib/haru/audio.ts';
	import type { HaruTrace } from '#lib/haru/trace.ts';
	import { PAD, EOP, EOS } from '#lib/haru/sampling.ts';
	import referenceTrace from '#lib/studio/reference-trace.json';
	import ActivationField from '#lib/studio/ActivationField.svelte';
	import Icon from '#lib/studio/Icon.svelte';
	import SessionSettings from '#lib/studio/SessionSettings.svelte';
	import '#lib/studio/studio.css';

	const hostedModel = Boolean(import.meta.env.VITE_HARU_MODEL_BASE_URL);
	const recordedFrames: HaruTrace[] = referenceTrace;
	const speechTokens = recordedFrames.filter(({ tokenId }) => tokenId !== PAD && tokenId !== EOP && tokenId !== EOS);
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
	const initialExampleFrame = recordedFrames.find((frame) => frame.frame >= recordedFrames.length / 2 && frame.outputRms > .1 && frame.tokenId !== PAD && frame.tokenId !== EOP)?.frame ?? 1;
	let playhead = $state(initialExampleFrame);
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
	let session = $state.raw<VoiceSession>();
	let snapshot = $state.raw<SessionSnapshot>(initialSession);
	let history = $state.raw<HaruTrace[]>([]);
	let elapsed = $state(0);
	let outputMuted = $state(false);
	let startedAt = 0;
	let readingTranscript = $state(false);
	const transcriptSectionId = $props.id();
	let busy = $derived(snapshot.phase === 'loading' || snapshot.phase === 'connecting');
	let live = $derived(snapshot.phase === 'live');
	let recorded = $derived(example);
	let ended = $derived(!live && !busy && !recorded && history.length > 0);
	let sourceFrames = $derived(recorded ? recordedFrames : history);
	let playheadFrame = $derived(recorded ? playhead : ended ? heldSessionFrame ?? history.at(-1)?.frame : undefined);
	let activeFrameNumber = $derived(inspectedFrame ?? playheadFrame);
	let lastFrame = $derived((activeFrameNumber === undefined ? undefined : sourceFrames.find((row) => row.frame === activeFrameNumber)) ?? sourceFrames.at(-1));
	let cursor = $derived(lastFrame?.frame ?? 0);
	let rangePosition = $derived(sourceFrames.length > 1 && playheadFrame !== undefined ? 100 * (playheadFrame - sourceFrames[0].frame) / (sourceFrames.at(-1)!.frame - sourceFrames[0].frame) : 0);
	let selectedFrames = $derived(sourceFrames.filter((row) => row.frame <= cursor).slice(-64));
	let sourceLabel = $derived(recorded ? 'Recorded trace' : live ? 'Live trace' : 'Session trace');
	let clock = $derived(`${String(Math.floor(elapsed / 60)).padStart(2, '0')}:${String(elapsed % 60).padStart(2, '0')}`);
	let sessionLabel = $derived(live ? (snapshot.muted ? 'Microphone muted' : 'On air') : busy ? 'Connecting' : snapshot.phase === 'error' ? 'Interrupted' : snapshot.status === 'Session ended' ? 'Ended' : 'Standby');
	let sessionTitle = $derived(live ? `Talking with ${settings.name || 'Haru'}` : busy ? 'Preparing Haru' : snapshot.phase === 'error' ? 'Session interrupted' : 'Talk with Haru');
	let description = $derived(snapshot.phase === 'error' ? snapshot.error || snapshot.status : busy ? snapshot.status : live ? (snapshot.status === 'GPU is catching up' ? snapshot.status : snapshot.muted ? 'Unmute your microphone to speak.' : 'Haru is listening and can respond while you speak.') : 'A two-way voice conversation, running on your device.');
	let sessionToken = $derived(lastFrame?.token || '—');
	let stepMs = $derived(lastFrame?.stepMs);
	const channels = [{ key: 'inputRms', label: 'Microphone' }, { key: 'outputRms', label: 'Haru' }] as const;
	let channelReadouts = $derived(channels.map(({ key, label }) => {
		const values = selectedFrames.map((frame) => frame[key]);
		const sample = lastFrame?.[key];
		const db = sample == null ? null : sample <= 0 ? -Infinity : 20 * Math.log10(sample);
		const points = values.map((sample, i) => {
			const magnitude = sample && sample > 0 ? Math.max(0, Math.min(1, (20 * Math.log10(sample) + 60) / 60)) : 0;
			const x = (64 - values.length + i) * 2 + 1;
			return `M${x},20v-${(magnitude * 17 + .5).toFixed(2)}`;
		}).join(' ');
		return { key, label, points, value: db === null ? '—' : Number.isFinite(db) ? db.toFixed(0) : '−∞' };
	}));

	onMount(() => {
		try {
			const saved = localStorage.getItem('haru-studio-settings');
			if (saved) settings = normalizeSettings(JSON.parse(saved));
		} catch { /* Browser storage is optional. */ }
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
		try { localStorage.setItem('haru-studio-settings', JSON.stringify(settings)); }
		catch { /* The settings still apply for this visit. */ }
		dialogOpen = false;
	}

	function connectAudio(node: HTMLAudioElement) {
		demoAudio = node;
		return () => { node.pause(); cancelAnimationFrame(animation); demoAudio = undefined; };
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
		if (isPlaying) { pauseExample(); return; }
		if (!demoAudio || !recordedFrames.length) return;
		if (playhead === recordedFrames.length) playhead = 1;
		playbackMessage = '';
		inspectedFrame = null;
		demoAudio.currentTime = (playhead - 1) / frameRate;
		try { await demoAudio.play(); }
		catch { playbackMessage = 'Audio playback is unavailable. Drag the timeline to inspect the trace.'; }
	}

	function scrub(value: number) {
		inspectedFrame = null;
		if (recorded) {
			playhead = value;
			if (demoAudio) demoAudio.currentTime = (value - 1) / frameRate;
		} else heldSessionFrame = value;
	}

	function seconds(frame: number) { return (frame / frameRate).toFixed(1); }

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

	function openTranscript() {
		readingTranscript = true;
		const section = document.getElementById(transcriptSectionId);
		section?.focus({ preventScroll: true });
		section?.scrollIntoView({ block: 'center' });
	}

	function returnToStudio() {
		readingTranscript = false;
		window.scrollTo({ top: 0 });
	}

	function downloadTranscript() {
		const url = URL.createObjectURL(new Blob([snapshot.transcript], { type: 'text/plain;charset=utf-8' }));
		const link = document.createElement('a');
		link.href = url;
		link.download = 'haru-transcript.txt';
		link.click();
		setTimeout(() => URL.revokeObjectURL(url), 1000);
	}
</script>

<svelte:head>
	<title>Haru · Speech lab</title>
	<meta name="description" content="Talk with Haru and inspect its speech activations in real time, entirely on your device." />
	<meta name="theme-color" content="#f1f3f6" />
</svelte:head>

<div class="studio-app">
	<header class="app-header">
		<div class="header-inner">
			<a class="wordmark" href={resolve('/')} aria-label="Haru home" onclick={(e) => { e.preventDefault(); returnToStudio(); }}><Icon name="haru" size={33} /><span>haru</span></a>
			<nav class="main-nav" aria-label="Studio navigation">
				<button type="button" disabled={!session} aria-current={!readingTranscript ? 'page' : undefined} onclick={returnToStudio}>Studio</button>
				<button type="button" disabled={!session} aria-current={readingTranscript ? 'location' : undefined} onclick={openTranscript}>Transcript</button>
			</nav>
			<div class="header-tools">
				<a class="source-link" href="https://huggingface.co/higurashi-ai/Haru-4B" target="_blank" rel="noreferrer">Model card <Icon name="arrow-up-right" size={14} /></a>
				<button type="button" class="settings-button" disabled={!session || busy || live} title={busy || live ? 'End your session to change settings' : 'Configure your session'} onclick={openSettings}><Icon name="sliders" size={17} /> Settings</button>
			</div>
		</div>
	</header>

	<main class="workspace">
		<div class="workspace-heading">
			<div><h1>Speech lab</h1><p>Talk with Haru and explore the signals behind its voice.</p></div>
			<a class="model-identity" href="https://huggingface.co/higurashi-ai/Haru-4B" target="_blank" rel="noreferrer" aria-label="Haru-4B model card"><span class="model-symbol"><Icon name="cpu" size={19} /></span><div><strong>Haru-4B</strong><span>On-device WebGPU</span></div></a>
		</div>

		<div class="workbench">
			<section class="activation-panel" aria-labelledby="field-title">
				<div class="field-header"><h2 id="field-title"><Icon name="layers" size={21} /> Activation field</h2><span class={['trace-source', { live }]}><i></i>{sourceLabel}</span></div>
				{#key recorded}<ActivationField history={sourceFrames} {recorded} playhead={playheadFrame} oninspect={(frame: number | null) => { inspectedFrame = frame; }} />{/key}
			</section>

			<aside class="session-rail" aria-label="Session and model readouts">
				<section class="call-section" aria-labelledby="call-title">
					<div class="call-meta"><span class={['call-state', { live, busy }]}><i></i>{sessionLabel}</span><span class="clock" aria-label={'Session duration ' + clock}><Icon name="timer" size={13} />{clock}</span></div>
					<div class="session-copy"><h2 id="call-title">{sessionTitle}</h2>
						<p class={{ error: snapshot.phase === 'error' }} role={snapshot.phase === 'error' ? 'alert' : undefined}>{description}</p>
					</div>
					{#if busy && snapshot.progress !== null}<progress max="1" value={snapshot.progress} aria-label="Model loading progress"></progress>{/if}
					<div class="session-actions">
						<button class="primary-button" type="button" disabled={!session} onclick={mainAction}><Icon name={busy || live ? 'stop' : 'mic'} size={18} />{live ? 'End session' : busy ? 'Cancel' : snapshot.phase === 'error' ? 'Try again' : 'Start session'}</button>
						{#if live}
							<button class="round-button" type="button" title={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'} aria-label={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'} aria-pressed={snapshot.muted} onclick={() => session?.setMuted(!snapshot.muted)}><Icon name={snapshot.muted ? 'mic-off' : 'mic'} size={17} /></button>
							<button class="round-button" type="button" title={outputMuted ? 'Unmute Haru' : 'Mute Haru'} aria-label={outputMuted ? 'Unmute Haru' : 'Mute Haru'} aria-pressed={outputMuted} onclick={toggleOutput}><Icon name={outputMuted ? 'volume-off' : 'volume'} size={17} /></button>
						{/if}
					</div>
					{#if !live && snapshot.phase !== 'error'}<p class="weight-note">{hostedModel ? 'First download is about 7.1 GB. Cached for future calls.' : 'First session loads 7.8 GB from this device’s local server.'}</p>{/if}
				</section>
				{#if (recorded || ended) && sourceFrames.length}
					<section class="playback-section" aria-label={recorded ? 'Recorded example' : 'Session timeline'}>
						<div class="playback-heading"><h3>{recorded ? 'Example reply' : 'Session timeline'}</h3><span>{seconds((recorded ? playhead : heldSessionFrame ?? sourceFrames.at(-1)!.frame) - 1)} / {seconds(sourceFrames.at(-1)!.frame)} s</span></div>
						<div class="playback-row">
							{#if recorded}<button type="button" class="play-example" disabled={!session} onclick={toggleExample} aria-label={isPlaying ? 'Pause example reply' : 'Play example reply'} title={isPlaying ? 'Pause example reply' : 'Play example reply'}><Icon name={isPlaying ? 'pause' : 'play'} size={15} /></button>{/if}
							<input type="range" disabled={!session} class="trace-slider" style:--played={rangePosition + '%'} min={sourceFrames[0].frame} max={sourceFrames.at(-1)!.frame} step="1" value={recorded ? playhead : heldSessionFrame ?? sourceFrames.at(-1)!.frame} aria-label={recorded ? 'Example trace position' : 'Session trace position'} aria-valuetext={'Frame ' + (recorded ? playhead : heldSessionFrame ?? sourceFrames.at(-1)!.frame)} oninput={(e) => scrub(e.currentTarget.valueAsNumber)} />
						</div>
						{#if playbackMessage}<p class="weight-note" role="status">{playbackMessage}</p>{/if}
					</section>
				{/if}
				<section class="channel-section" aria-labelledby="channel-title">
					<div class="section-heading"><h2 id="channel-title">Duplex channels</h2><span class="tiny-source">{inspectedFrame !== null ? 'Inspected' : recorded ? 'Reference' : live ? 'Live' : ended ? 'Session' : 'Standby'}</span></div>
					{#each channelReadouts as channel (channel.key)}
						<div class={['channel-row', { out: channel.key === 'outputRms' }]}><div class="channel-name"><i></i>{channel.label}</div><svg class="spark" viewBox="0 0 128 23" preserveAspectRatio="none" aria-hidden="true"><path d={channel.points} /></svg><div class="channel-value">{channel.value}<small> dBFS</small></div></div>
					{/each}
				</section>
			</aside>
		</div>

		<div class="lower-deck">
			<section class="transcript-section" aria-labelledby="transcript-title" tabindex="-1" id={transcriptSectionId}>
				<div class="section-heading"><h2 id="transcript-title"><Icon name="transcript" size={18} /> Session transcript</h2>
					{#if recorded}<span class="tiny-source">Recorded example</span>
					{:else if snapshot.transcript.trim()}<button class="text-button" type="button" onclick={downloadTranscript}><Icon name="download" size={14} />Download</button>{/if}
				</div>
				<div class={['transcript-body', { filled: recorded || snapshot.transcript.trim() }]}>
					{#if recorded}<span class="speaker">Haru</span><p class="recorded-words">{#each phrases as phrase (phrase.first)}<button class="phrase" type="button" disabled={!session} title={'Go to frame ' + phrase.first} aria-label={'Go to “' + phrase.text.trim() + '”'} onclick={() => scrub(phrase.first)}>{#each phrase.tokens as item (item.frame)}<span class={{ current: item.frame === cursor, future: item.frame > cursor }}>{item.token}</span>{/each}</button>{/each}</p>
					{:else if snapshot.transcript.trim()}<span class="speaker">{settings.name || 'Haru'}</span><p>{snapshot.transcript.trim()}</p>
					{:else}<span class="empty-line" aria-hidden="true"></span><p>Haru’s words will appear here when you start talking.</p>{/if}
				</div>
			</section>
			<section class="frame-section" aria-labelledby="frame-title"><div class="section-heading"><h2 id="frame-title"><Icon name="wave" size={18} /> Frame readout</h2><span class="tiny-source">{inspectedFrame !== null ? 'Inspected' : recorded ? 'Reference' : live ? 'Live' : ended ? 'Session' : 'Standby'}</span></div>
				<dl class="frame-data"><div><dt>Frame</dt><dd>{lastFrame?.frame ?? '—'}</dd></div><div><dt>Step time</dt><dd>{stepMs == null ? '—' : Math.round(stepMs)}{#if stepMs != null}<small> ms</small>{/if}</dd></div><div><dt>Token</dt><dd class="token" title={lastFrame ? `Token ${lastFrame.tokenId} · ${sessionToken}` : undefined}>{sessionToken}</dd></div></dl>
			</section>
		</div>
		<footer class="workspace-footer"><span><Icon name="lock" size={13} /> Your audio stays on this device.</span><span>24 kHz audio <b>·</b> 7.5 frames/s</span></footer>
	</main>
</div>

<audio src={asset('haru-example.mp3')} preload="none" {@attach connectAudio}
	onplay={() => { isPlaying = true; cancelAnimationFrame(animation); followAudio(); }}
	onpause={() => { isPlaying = false; cancelAnimationFrame(animation); }}
	onended={() => { playhead = recordedFrames.length; }}></audio>

{#if dialogOpen}<SessionSettings bind:settings={draftSettings} bind:reference={draftReference} onsave={saveSettings} oncancel={() => { dialogOpen = false; }} />{/if}
