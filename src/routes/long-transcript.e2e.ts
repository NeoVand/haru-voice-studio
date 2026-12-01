import { expect, test } from '@playwright/test';

test.use({
	viewport: { width: 390, height: 844 },
	permissions: ['microphone'],
	launchOptions: { args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'] }
});

test('speaking adds timestamped rows without moving the mobile call controls', async ({ page }) => {
	// Keep real microphone capture, the session controller, and playback. Give the UI
	// predictable words without requiring the model download or a hardware GPU in CI.
	await page.addInitScript(() => {
		Object.defineProperty(navigator, 'gpu', { value: {} });
		const script = new Blob([`
			let frame = 0;
			const words = ['The', ' river', ' is', ' very', ' quiet', ' this', ' evening.', ' ', ' ', ' '];
			self.onmessage = ({ data }) => {
				if (!['start', 'step'].includes(data.kind)) return;
				const text = words[frame++ % words.length];
				const audio = new Float32Array(3200);
				const trace = {
					frame, tokenId: text.trim() ? 1 : 248076, token: text,
					inputRms: 0, outputRms: 0, stepMs: 1, inputLatent: null, outputLatent: [],
					hidden: frame % 3 === 1 ? Array(64).fill(1) : null
				};
				self.postMessage({ kind: 'frame', frame: { audio, text, trace, done: false } }, [audio.buffer]);
			};
		`], { type: 'text/javascript' });
		const workerUrl = URL.createObjectURL(script);
		window.Worker = class extends Worker {
			constructor() { super(workerUrl); }
		};
	});
	await page.goto('/');
	await page.getByRole('button', { name: 'Start session' }).click();
	const end = page.getByRole('button', { name: 'End session' });
	await expect(end).toBeVisible();
	const location = () => end.evaluate((node) => node.getBoundingClientRect().top + window.scrollY);
	const initialTop = await location();
	const rows = page.locator('.transcript-body .transcript-row');
	await expect(rows.nth(3)).toContainText('river', { timeout: 12_000 });
	expect(Math.abs((await location()) - initialTop)).toBeLessThan(1);
	await expect(rows.first().locator('time')).toHaveText(/0:00/);
	await end.click();
	await page.getByRole('button', { name: 'Transcript', exact: true }).click();
	const full = page.getByRole('dialog').locator('.reading');
	await expect(full).toContainText('The river is very quiet this evening.');
	await expect(full.locator('time').nth(3)).toBeVisible();
});
