<script lang="ts">
	import { onMount } from 'svelte';
	import { asset, resolve } from '$app/paths';
	import { VoiceSession, initialSession, type SessionSnapshot } from '#lib/haru/session.ts';
	import { defaultSettings, normalizeSettings, type HaruSettings } from '#lib/haru/settings.ts';
	import type { VoiceReference } from '#lib/haru/audio.ts';
	import Icon from '#lib/studio/Icon.svelte';
	import SessionSettings from '#lib/studio/SessionSettings.svelte';
	import '#lib/studio/studio.css';

	const hostedModel = Boolean(import.meta.env.VITE_HARU_MODEL_BASE_URL);
	const startHint = hostedModel
		? 'First use downloads about 7.8 GB from Hugging Face.'
		: 'Start a session and speak naturally.';

	let view = $state<'studio' | 'transcript'>('studio');
	let settings = $state<HaruSettings>(defaultSettings());
	let reference = $state.raw<VoiceReference | null>(null);
	let draftSettings = $state<HaruSettings>(defaultSettings());
	let draftReference = $state.raw<VoiceReference | null>(null);
	let dialogOpen = $state(false);
	let session: VoiceSession | undefined;
	let snapshot = $state.raw<SessionSnapshot>(initialSession);
	let elapsed = $state(0);
	let outputMuted = $state(false);
	let hasStarted = $state(false);
	let startedAt = 0;
	let busy = $derived(snapshot.phase === 'loading' || snapshot.phase === 'connecting');
	let live = $derived(snapshot.phase === 'live');
	let statusLabel = $derived(live ? 'Session live' : busy ? 'Preparing session' : snapshot.phase === 'error' ? 'Session paused' : 'Standby');
	let clock = $derived(`${String(Math.floor(elapsed / 60)).padStart(2, '0')}:${String(elapsed % 60).padStart(2, '0')}`);
	let heading = $derived(live ? (snapshot.muted ? 'Microphone muted' : 'Listening to you') : snapshot.phase === 'connecting' ? 'Connecting microphone' : busy ? 'Preparing Haru' : snapshot.phase === 'error' ? 'Session interrupted' : 'Talk with Haru');
	let description = $derived(live ? (snapshot.muted ? 'Unmute to keep talking with Haru.' : snapshot.status === 'GPU is catching up' ? 'Your GPU is catching up. Keep the session open.' : 'Speak naturally. Haru listens and responds in real time.')
		: snapshot.phase === 'error' ? snapshot.error || snapshot.status
		: busy ? snapshot.status || 'Loading the model on your device…' : startHint);
	const metrics = [
		{ label: 'Model', value: 'Haru-4B', icon: 'cpu' },
		{ label: 'Runtime', value: 'WebGPU', icon: 'studio' },
		{ label: 'Audio', value: '24 kHz · Mono', icon: 'wave' }
	] as const;

	onMount(() => {
		try {
			const saved = localStorage.getItem('haru-studio-settings');
			if (saved) settings = normalizeSettings(JSON.parse(saved));
		} catch { /* Browser storage is optional. */ }
		session = new VoiceSession((next) => {
			if (next.phase === 'live' && snapshot.phase !== 'live') startedAt = Date.now();
			if (startedAt) elapsed = Math.floor((Date.now() - startedAt) / 1000);
			if (next.phase !== 'live') startedAt = 0;
			snapshot = next;
		});
		const timer = setInterval(() => {
			if (startedAt) elapsed = Math.floor((Date.now() - startedAt) / 1000);
		}, 250);
		return () => {
			clearInterval(timer);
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

	function mainAction() {
		if (!session) return;
		if (busy || live) {
			session.stop();
			return;
		}
		elapsed = 0;
		outputMuted = false;
		session.setVolume(1);
		hasStarted = true;
		void session.start($state.snapshot(settings), reference);
	}

	function toggleOutput() {
		outputMuted = !outputMuted;
		session?.setVolume(outputMuted ? 0 : 1);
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
	<title>Haru — Voice studio</title>
	<meta name="description" content="Talk with Haru-4B in a private, on-device voice studio." />
	<meta name="theme-color" content="#fbfafb" />
</svelte:head>

<div class="studio-app">
	<header class="app-header">
		<div class="header-content">
			<div class="header-nav">
				<a class="brand" href={resolve('/')} aria-label="Haru home" onclick={(event) => { event.preventDefault(); view = 'studio'; }}>
					<img src={asset('haru-mark.svg')} alt="" width="34" height="34" /><span>Haru</span>
				</a>
				<div class="brand-divider"></div>
				<nav class="main-nav" aria-label="Main navigation">
					<button type="button" class={{ current: view === 'studio' }} aria-pressed={view === 'studio'} onclick={() => { view = 'studio'; }}><Icon name="studio" size={15} /> Studio</button>
					<button type="button" class={{ current: view === 'transcript' }} aria-pressed={view === 'transcript'} onclick={() => { view = 'transcript'; }}><Icon name="transcript" size={15} /> Transcript</button>
				</nav>
			</div>
			<div class="local-label"><i></i><span>On-device</span></div>
		</div>
	</header>

	<main>
		<div class="page-heading">
			<div>
				<h1>{view === 'studio' ? 'Voice studio' : 'Transcript'}</h1>
				<p>{view === 'studio' ? 'Real-time voice conversation, right in your browser.' : 'Follow Haru’s words as your conversation unfolds.'}</p>
			</div>
			{#if view === 'studio'}
				<button class="secondary-button" type="button" disabled={busy || live} title={busy || live ? 'End the session to change settings' : 'Configure your session'} onclick={openSettings}><Icon name="sliders" size={17} /> Settings</button>
			{:else}
				<div class="transcript-actions">
					{#if live || busy}<button class="secondary-button" type="button" onclick={mainAction}><Icon name="stop" size={15} /> {live ? 'End session' : 'Cancel'}</button>{/if}
					{#if snapshot.transcript.trim()}<button class="secondary-button" type="button" onclick={downloadTranscript}><Icon name="download" size={16} /> Download</button>{/if}
				</div>
			{/if}
		</div>

		<div class="console">
			{#if view === 'studio'}
				<section class="voice-stage" aria-label="Voice session">
					<div class="stage-decoration" aria-hidden="true"></div>
					<div class="stage-top">
						<div class={['session-status', { live, busy }]}><i></i>{statusLabel}</div>
						<div class="timer" aria-label={'Session duration ' + clock}><Icon name="timer" size={14} /><span>{clock}</span></div>
					</div>
					<div class="stage-center">
						<div class={['orb-space', { live, busy }]} style:--input-level={live ? snapshot.level : 0}>
							<img class="voice-orb" src={asset('haru-orb.webp')} alt="" fetchpriority="high" />
						</div>
						<div class="session-copy" aria-live="polite" aria-atomic="true">
							<h2>{heading}</h2>
							<p class={{ error: snapshot.phase === 'error' }} role={snapshot.phase === 'error' ? 'alert' : undefined}>{description}</p>
						</div>
						{#if busy && snapshot.progress !== null}
							<progress max="1" value={snapshot.progress} aria-label="Model loading progress"></progress>
						{/if}
						{#if snapshot.phase === 'loading'}
							<small class="weight-note">{hostedModel ? 'Haru downloads its model weights from Hugging Face on first use. Your audio stays on this device.' : 'The first session loads about 7.8 GB of model weights from your local server.'}</small>
						{/if}
						<div class="session-actions">
							{#if live}
								<button class="round-button" type="button" title={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'} aria-label={snapshot.muted ? 'Unmute microphone' : 'Mute microphone'} aria-pressed={snapshot.muted} onclick={() => { session?.setMuted(!snapshot.muted); }}>
									<Icon name={snapshot.muted ? 'mic-off' : 'mic'} size={17} />
								</button>
							{/if}
							<button class="primary-button" type="button" onclick={mainAction}>
								<Icon name={busy || live ? 'stop' : 'mic'} size={18} />
								{live ? 'End session' : busy ? 'Cancel' : snapshot.phase === 'error' ? 'Try again' : 'Start session'}
							</button>
							{#if live}
								<button class="round-button" type="button" title={outputMuted ? 'Unmute Haru' : 'Mute Haru'} aria-label={outputMuted ? 'Unmute Haru' : 'Mute Haru'} aria-pressed={outputMuted} onclick={toggleOutput}><Icon name={outputMuted ? 'volume-off' : 'volume'} size={17} /></button>
							{/if}
						</div>
					</div>
				</section>
			{:else}
				<section class="transcript-stage" aria-label="Session transcript">
					<div class="stage-top">
						<div class={['session-status', { live, busy }]}><i></i>{statusLabel}</div>
						<div class="timer" aria-label={'Session duration ' + clock}><Icon name="timer" size={14} /><span>{clock}</span></div>
					</div>
					{#if snapshot.transcript.trim()}
						<div class="transcript-body"><div class="speaker"><img src={asset('haru-mark.svg')} alt="" />Haru</div><p>{snapshot.transcript}</p></div>
					{:else}
						<div class="transcript-empty">
							<div class="empty-icon"><Icon name="transcript" size={28} /></div>
							<h2>No transcript yet</h2>
							<p>{live || busy || hasStarted ? 'Haru’s generated speech will appear here.' : 'Start a voice session to see Haru’s words here.'}</p>
							<button class="secondary-button" type="button" onclick={() => { view = 'studio'; }}>Back to studio</button>
						</div>
					{/if}
				</section>
			{/if}
			<div class="instrument-strip" aria-label="Session specifications">
				{#each metrics as metric (metric.label)}
					<div class="metric">
						<span class="metric-icon"><Icon name={metric.icon} size={19} /></span>
						<div><span>{metric.label}</span><strong>{metric.value}</strong></div>
					</div>
				{/each}
			</div>
		</div>
		<footer class="workspace-footer">
			<span><Icon name="lock" size={13} /> Your audio stays on this device.</span>
			<a href="https://huggingface.co/higurashi-ai/Haru-4B" target="_blank" rel="noreferrer">Model card <Icon name="arrow-up-right" size={13} /></a>
		</footer>
	</main>
</div>

{#if dialogOpen}
	<SessionSettings bind:settings={draftSettings} bind:reference={draftReference} onsave={saveSettings} oncancel={() => { dialogOpen = false; }} />
{/if}
