<script lang="ts">
	import { onDestroy } from 'svelte';
	import { readVoiceReference, type VoiceReference } from '#lib/haru/audio.ts';
	import Icon from './Icon.svelte';

	let { reference = $bindable(), onbusy }: {
		reference: VoiceReference | null;
		onbusy: (busy: boolean) => void;
	} = $props();

	let error = $state('');
	let recording = $state(false);
	let processing = $state(false);
	let elapsed = $state(0);
	let recorder: MediaRecorder | undefined;
	let media: MediaStream | undefined;
	let timer: ReturnType<typeof setInterval> | undefined;
	let active = true;
	let recordingStarted = 0;

	function releaseMic() {
		clearInterval(timer);
		for (const track of media?.getTracks() ?? []) track.stop();
		media = undefined;
	}

	async function selectFile(file: File) {
		error = '';
		processing = true;
		onbusy(true);
		try {
			const voice = await readVoiceReference(file);
			if (active) reference = voice;
		} catch (cause) {
			if (active) error = cause instanceof Error ? cause.message : 'This audio file could not be read.';
		} finally {
			if (active) {
				processing = false;
				onbusy(false);
			}
		}
	}

	async function record() {
		if (recording) {
			recorder?.stop();
			return;
		}

		error = '';
		processing = true;
		onbusy(true);
		try {
			if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
				throw new Error('Recording is unavailable in this browser. Choose an audio file instead.');
			}
			media = await navigator.mediaDevices.getUserMedia({ audio: true });
			if (!active) {
				releaseMic();
				return;
			}
			const instance = new MediaRecorder(media);
			recorder = instance;
			const chunks: Blob[] = [];
			instance.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
			instance.onstop = () => {
				releaseMic();
				if (!active) return;
				recording = false;
				const type = instance.mimeType || chunks[0]?.type || 'audio/webm';
				const extension = type.includes('mp4') ? 'm4a' : type.includes('ogg') ? 'ogg' : 'webm';
				void selectFile(new File(chunks, `Voice recording.${extension}`, { type }));
			};
			instance.start();
			recording = true;
			processing = false;
			recordingStarted = Date.now();
			elapsed = 0;
			timer = setInterval(() => {
				elapsed = Math.floor((Date.now() - recordingStarted) / 1000);
				if (elapsed >= 180 && instance.state === 'recording') instance.stop();
			}, 250);
		} catch (cause) {
			releaseMic();
			if (!active) return;
			error = cause instanceof DOMException && cause.name === 'NotAllowedError'
				? 'Allow microphone access in your browser to record a voice.'
				: cause instanceof Error ? cause.message : 'The microphone could not be opened.';
			processing = false;
			onbusy(false);
		}
	}

	onDestroy(() => {
		active = false;
		if (recorder?.state === 'recording') recorder.stop();
		releaseMic();
		onbusy(false);
	});
</script>

<div class="field-heading">Voice reference <span>Optional</span></div>
<p class="description">Give Haru a voice with 3 seconds to 3 minutes of clear speech from one speaker. Choose your own voice or one you have permission to use.</p>
{#if reference}
	<div class="file-row">
		<Icon name="wave" size={22} />
		<div><strong>{reference.name}</strong><small>{Math.round(reference.duration)} seconds</small></div>
		<button type="button" class="icon-button" title="Remove voice reference" aria-label="Remove voice reference" disabled={recording || processing} onclick={() => { reference = null; }}>
			<Icon name="close" size={17} />
		</button>
	</div>
{/if}
<div class="actions">
	<label class={['upload', { disabled: recording || processing }]}>
		<Icon name="upload" size={16} /> Choose audio
		<input type="file" accept="audio/*" disabled={recording || processing} onchange={(event) => {
			const input = event.currentTarget;
			const file = input.files?.[0];
			if (file) void selectFile(file);
			input.value = '';
		}} />
	</label>
	<button class="record" type="button" disabled={processing} onclick={record}>
		<Icon name={recording ? 'stop' : 'mic'} size={16} />
		{recording ? `Stop · ${elapsed}s` : 'Record a clip'}
	</button>
</div>
{#if processing}<p class="hint" role="status">Preparing audio…</p>{/if}
{#if error}<p class="error" role="alert">{error}</p>{/if}

<style>
	.field-heading { font-size: 14px; font-weight: 650; }
	.field-heading span { font-size: 12px; color: var(--muted); margin-left: 5px; font-weight: 450; }
	.description, .hint, .error { font-size: 13px; line-height: 1.55; }
	.description, .hint { color: var(--muted); }
	.description { margin: 6px 0 16px; }
	.error { color: #f4c3a8; }
	.actions, .file-row { display: flex; align-items: center; gap: 8px; }
	.upload, .record { display: inline-flex; position: relative; gap: 8px; align-items: center; justify-content: center; border: 1px solid var(--rule); border-radius: 8px; font: inherit; font-size: 13px; font-weight: 580; color: inherit; background: var(--inset-surface); padding: 9px 13px; cursor: pointer; }
	.upload input { position: absolute; opacity: 0; width: 100%; height: 100%; inset: 0; cursor: pointer; }
	.upload:focus-within { outline: 3px solid var(--ink); outline-offset: 2px; }
	.upload:hover, .record:hover { background: #263537; }
	.disabled, .record:disabled { opacity: .45; cursor: default; }
	.file-row { border: 1px solid var(--rule); padding: 12px; border-radius: 9px; margin: 0 0 12px; color: var(--accent); }
	.file-row div { flex: 1; min-width: 0; }
	.file-row strong, .file-row small { display: block; }
	.file-row strong { overflow-wrap: anywhere; font-size: 13px; color: var(--ink); }
	.file-row small { color: var(--muted); font-size: 12px; margin-top: 3px; }
	.icon-button { display: grid; place-items: center; padding: 6px; border: 0; border-radius: 4px; background: transparent; color: var(--muted); cursor: pointer; }
</style>
