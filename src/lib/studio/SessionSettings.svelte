<script lang="ts">
	import { defaultSettings, languages, type HaruSettings } from '#lib/haru/settings.ts';
	import type { VoiceReference } from '#lib/haru/audio.ts';
	import Icon from './Icon.svelte';
	import VoiceReferenceInput from './VoiceReferenceInput.svelte';

	let { settings = $bindable(), reference = $bindable(), onsave, oncancel }: {
		settings: HaruSettings;
		reference: VoiceReference | null;
		onsave: () => void;
		oncancel: () => void;
	} = $props();

	const sections = ['Character', 'Voice', 'Generation'] as const;
	let tab = $state<(typeof sections)[number]>('Character');
	let busy = $state(false);
	const numericControls = [
		{ key: 'topK', label: 'Top K', min: 0, max: 248320, step: 1 },
		{ key: 'eopBias', label: 'Speech onset bias', min: -100, max: 100, step: 'any' },
		{ key: 'maxFrames', label: 'Session frame limit', min: 1, max: 27000, step: 1 }
	] as const;
	const dryControls = [
		{ key: 'dryMultiplier', label: 'Multiplier', min: 0, max: 100, step: 'any' },
		{ key: 'dryBase', label: 'Base', min: 1, max: 100, step: 'any' },
		{ key: 'dryAllowedLength', label: 'Allowed length', min: 1, max: 1024, step: 1 },
		{ key: 'dryLookback', label: 'Lookback window', min: 1, max: 27000, step: 1 },
		{ key: 'dryMaxMatchLength', label: 'Max. match length', min: 1, max: 1024, step: 1 },
		{ key: 'dryMaxPenalty', label: 'Max. penalty', min: 0, max: 1000, step: 'any' }
	] as const;

	function showDialog(dialog: HTMLDialogElement) {
		dialog.showModal();
	}

	function reset() {
		settings = defaultSettings();
		reference = null;
	}
</script>

<dialog {@attach showDialog} onclose={oncancel} aria-labelledby="settings-title">
	<div class="dialog-shell">
		<header>
			<div>
				<h2 id="settings-title">Session settings</h2>
				<p>Shape Haru’s voice and conversation style.</p>
			</div>
			<button type="button" class="icon-button" onclick={oncancel} aria-label="Close settings"><Icon name="close" size={19} /></button>
		</header>
		<nav aria-label="Settings sections">
			{#each sections as section (section)}
				<button type="button" aria-pressed={section === tab} disabled={busy && section !== tab} class={{ selected: section === tab }} onclick={() => { tab = section; }}>{section}</button>
			{/each}
		</nav>
		<form onsubmit={(event) => { event.preventDefault(); onsave(); }}>
			<div class="fields">
				{#if tab === 'Character'}
					<div class="two">
						<label>Name<input bind:value={settings.name} placeholder="Character name" /></label>
						<label>Language<select bind:value={settings.language}>{#each languages as language (language.code)}<option value={language.code}>{language.label}</option>{/each}</select></label>
					</div>
					<label>Persona<textarea rows="3" bind:value={settings.persona} placeholder="Describe how Haru should sound and behave."></textarea></label>
					<div class="two">
						<label>Gender<select bind:value={settings.gender}><option value="">Unspecified</option><option value="female">Female</option><option value="male">Male</option></select></label>
						<label>Backchannel frequency<select bind:value={settings.backchannel}><option value="">Default</option><option value="low">Low</option><option value="mid">Medium</option><option value="high">High</option></select></label>
					</div>
					<details>
						<summary>Conversation context <Icon name="chevron" size={16} /></summary>
						<div class="detail-fields">
							<label>Your name<input bind:value={settings.otherName} placeholder="Optional" /></label>
							<label>Relationship<input bind:value={settings.relationship} placeholder="How you know each other" /></label>
							<label>Situation<textarea rows="2" bind:value={settings.situation} placeholder="Set the scene for this conversation"></textarea></label>
						</div>
					</details>
					<label class="toggle"><span>Let Haru speak first</span><input type="checkbox" bind:checked={settings.speakFirst} /></label>
				{:else if tab === 'Voice'}
					<section><VoiceReferenceInput bind:reference onbusy={(value: boolean) => { busy = value; }} /></section>
					<div class="line"></div>
					<label><span class="range-label">Voice guidance <output>{settings.guidanceScale.toFixed(2)}</output></span><input type="range" min="1" max="2" step=".05" bind:value={settings.guidanceScale} /><small>Adjust how strongly the reference guides Haru’s speech.</small></label>
					<label>Reference duration limit (seconds)<input type="number" min="3" max="180" step="1" bind:value={settings.referenceSeconds} /></label>
					{#if import.meta.env.VITE_HARU_MODEL_BASE_URL}
						<div class="codec-choice">
							<label class="toggle">
								<span>Use experimental 4-bit speech codec</span>
								<input type="checkbox" bind:checked={settings.compactCodec} aria-describedby="codec-hint" />
							</label>
							<small id="codec-hint">5.44 GB first download. Tested on one short English conversation. Haru’s replies and voice may change.</small>
						</div>
					{/if}
				{:else}
					<label><span class="range-label">Temperature <output>{settings.temperature.toFixed(2)}</output></span><input type="range" min="0" max="10" step=".01" bind:value={settings.temperature} /><small>Higher values make the generated text more varied.</small></label>
					<label><span class="range-label">Top P <output>{settings.topP.toFixed(2)}</output></span><input type="range" min="0" max="1" step=".01" bind:value={settings.topP} /></label>
					<div class="two">
						{#each numericControls as control (control.key)}
							<div class="number-field">
								<label>{control.label}<input type="number" min={control.min} max={control.max} step={control.step} bind:value={settings[control.key]} aria-describedby={control.key === 'eopBias' ? 'speech-onset-hint' : undefined} /></label>
								{#if control.key === 'eopBias'}<small id="speech-onset-hint">Positive values make Haru start speaking sooner.</small>{/if}
							</div>
						{/each}
						<label>Random seed<input type="number" min="0" max="4294967295" step="1" placeholder="Random" value={settings.seed ?? ''} oninput={(event) => {
							const value = event.currentTarget.valueAsNumber;
							settings.seed = Number.isFinite(value) ? value : null;
						}} /></label>
					</div>
					<details>
						<summary>Repetition controls <Icon name="chevron" size={16} /></summary>
						<div class="detail-fields">
							<label class="toggle"><span>Enable DRY penalty</span><input type="checkbox" bind:checked={settings.dryEnabled} /></label>
							<div class="two">
								{#each dryControls as control (control.key)}
									<label>{control.label}<input type="number" min={control.min} max={control.max} step={control.step} disabled={!settings.dryEnabled} bind:value={settings[control.key]} /></label>
								{/each}
							</div>
						</div>
					</details>
				{/if}
			</div>
			<footer>
				<button class="reset" type="button" onclick={reset} disabled={busy}>Reset defaults</button>
				<button class="save" type="submit" disabled={busy}>Save settings</button>
			</footer>
		</form>
	</div>
</dialog>

<style>
	dialog { position: fixed; box-sizing: border-box; padding: 0; width: min(510px, calc(100vw - 28px)); max-height: min(780px, calc(100dvh - 48px)); background: var(--surface); border: 1px solid #51605a; border-radius: 9px; font-family: var(--sans); color: var(--ink); box-shadow: 0 25px 100px #0008; overflow: hidden; }
	dialog::backdrop { background: rgba(3,10,13,.73); backdrop-filter: blur(7px); }
	.dialog-shell { display: flex; flex-direction: column; max-height: min(778px, calc(100dvh - 50px)); }
	header { display: flex; justify-content: space-between; align-items: flex-start; gap: 18px; padding: 27px 28px 21px; }
	h2 { font: 400 26px/1 var(--sans); letter-spacing: -.035em; margin: 0; line-height: 1.15; }
	header p { font-size: 13px; color: var(--muted); margin: 5px 0 0; }
	.icon-button { width: 30px; height: 30px; display: grid; place-items: center; background: var(--inset-surface); border: 0; border-radius: 50%; color: var(--ink); cursor: pointer; }
	nav { display: flex; margin: 0 28px 14px; padding: 3px; border: 1px solid var(--rule); border-radius: 10px; background: var(--inset-surface); gap: 2px; flex-shrink: 0; }
	nav button { flex: 1; padding: 8px 5px; border-radius: 7px; border: 0; background: none; font: inherit; color: var(--muted); font-size: 13px; cursor: pointer; }
	nav button.selected { background: #2c3c3d; color: var(--ink); font-weight: 650; box-shadow: 0 1px 3px #0002; }
	form { display: flex; flex-direction: column; min-height: 0; }
	.fields { padding: 7px 28px 24px; overflow: auto; display: flex; flex-direction: column; gap: 18px; }
	.fields label { display: flex; flex-direction: column; gap: 7px; font-size: 13px; font-weight: 590; }
	input:not([type=checkbox], [type=range]), select, textarea { width: 100%; box-sizing: border-box; font: inherit; font-size: 14px; font-weight: 440; color: var(--ink); border-radius: 9px; border: 1px solid var(--rule); background: var(--inset-surface); padding: 9px 10px; }
	textarea { resize: vertical; min-height: 55px; }
	input:disabled, button:disabled { opacity: .5; }
	.two { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 14px; }
	.number-field small, .codec-choice small { display: block; margin-top: 6px; }
	.fields small { font-weight: 420; color: var(--muted); font-size: 12px; line-height: 1.5; }
	.range-label { display: flex; justify-content: space-between; align-items: center; }
	output { color: var(--accent); font-size: 12px; font-variant-numeric: tabular-nums; }
	input[type=range] { accent-color: var(--accent); width: 100%; margin: 5px 0; }
	.fields label.toggle { display: flex; flex-direction: row; justify-content: space-between; align-items: center; }
	.toggle input { appearance: none; width: 32px; height: 19px; background: #4d5e5c; border-radius: 20px; position: relative; cursor: pointer; margin: 0; }
	.toggle input:before { content: ''; width: 13px; height: 13px; border-radius: 100%; background: #e3e8dc; position: absolute; left: 3px; top: 3px; }
	.toggle input:checked { background: var(--accent); }
	.toggle input:checked:before { left: 16px; }
	details, .line { border-top: 1px solid var(--rule); }
	summary { list-style: none; display: flex; align-items: center; justify-content: space-between; font-size: 13px; font-weight: 600; cursor: pointer; padding-top: 14px; }
	summary::-webkit-details-marker { display: none; }
	details[open] summary :global(svg) { transform: rotate(180deg); }
	.detail-fields { display: flex; flex-direction: column; gap: 14px; margin-top: 16px; }
	footer { border-top: 1px solid var(--rule); padding: 15px 28px 18px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
	footer button { font: inherit; font-size: 13px; font-weight: 600; cursor: pointer; }
	.save { background: #c5ccba; color: #101917; border: none; border-radius: 7px; padding: 11px 17px; }
	.save:hover { background: #dee3d5; }
	.reset { border: none; color: var(--muted); background: transparent; padding: 8px 0; }
	@media(max-width: 480px) { header { padding: 21px 18px 18px; } nav { margin-left: 18px; margin-right: 18px; } .fields { padding-left: 18px; padding-right: 18px; } footer { padding: 14px 18px; } }
</style>
