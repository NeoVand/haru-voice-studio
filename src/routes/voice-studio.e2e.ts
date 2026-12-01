import { expect, test } from '@playwright/test';

test('session settings persist locally and unsaved edits can be discarded', async ({ page }) => {
	await page.goto('/');
	await page.getByRole('button', { name: 'Settings', exact: true }).click();
	const dialog = page.getByRole('dialog');
	const language = dialog.getByLabel('Language');
	await language.selectOption('ja');
	await dialog.getByRole('button', { name: 'Save settings' }).click();

	await page.reload();
	await page.getByRole('button', { name: 'Settings', exact: true }).click();
	await expect(language).toHaveValue('ja');
	await language.selectOption('fr');
	await page.keyboard.press('Escape');
	await page.getByRole('button', { name: 'Settings', exact: true }).click();
	await expect(language).toHaveValue('ja');
});

test('explains a missing WebGPU adapter before requesting any model files', async ({ page }) => {
	const modelRequests: string[] = [];
	page.on('request', (request) => {
		if (new URL(request.url()).pathname.startsWith('/models/')) modelRequests.push(request.url());
	});
	await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }));
	await page.goto('/');
	await page.getByRole('button', { name: 'Start session' }).click();
	await expect(page.getByRole('alert')).toContainText('WebGPU');
	await expect(page.getByRole('button', { name: 'Try again' })).toBeVisible();
	expect(modelRequests).toEqual([]);
});

test('the recorded trace scrubs and plays without loading model weights', async ({ page }) => {
	const weights: string[] = [];
	page.on('request', (request) => {
		if (new URL(request.url()).pathname.includes('/models/haru-4b/')) weights.push(request.url());
	});
	await page.goto('/');
	const timeline = page.getByRole('slider', { name: 'Example trace position' });
	await expect(timeline).toBeEnabled();
	await timeline.focus();
	await timeline.press('Home');
	await expect(timeline).toHaveValue('1');
	await expect(page.locator('.frame-data dd').first()).toHaveText('1');
	await page.getByRole('button', { name: 'Play example reply' }).click();
	await expect.poll(async () => Number(await timeline.inputValue())).toBeGreaterThan(2);
	await page.getByRole('button', { name: 'Pause example reply' }).click();
	expect(await page.locator('audio').evaluate((audio: HTMLAudioElement) => audio.played.start(0))).toBe(0);
	await page.getByRole('button', { name: 'Go to “What is your name?”' }).click();
	await expect(page.locator('.frame-data dd.token')).toHaveText('What');
	await page.getByRole('button', { name: 'Hidden state' }).click();
	await expect(page.getByRole('button', { name: 'Hidden state' })).toHaveAttribute('aria-pressed', 'true');
	expect(weights).toEqual([]);
});

test('untouched example plays from the greeting and resumes at its paused position', async ({ page }) => {
	await page.goto('/');
	const audio = page.locator('audio');
	const timeline = page.getByRole('slider', { name: 'Example trace position' });
	await expect(timeline).toBeEnabled();
	const poster = Number(await timeline.inputValue());
	const play = page.getByRole('button', { name: 'Play example reply' });
	await audio.evaluate((element: HTMLAudioElement) => {
		element.addEventListener(
			'loadedmetadata',
			() => {
				element.dataset.initialPosition = String(element.currentTime);
			},
			{ once: true }
		);
	});
	const pause = page.getByRole('button', { name: 'Pause example reply' });
	await play.click();
	await expect
		.poll(() => audio.evaluate((element: HTMLAudioElement) => element.currentTime))
		.toBeGreaterThan(6);
	await pause.click();
	const greeting = Number(await audio.getAttribute('data-initial-position'));
	// The recording's first word starts at frame 44 (5.73 s).
	expect(greeting).toBeGreaterThan(5.4);
	expect(greeting).toBeLessThan(5.73);
	expect(poster).toBeGreaterThan(44);
	const pausedAt = await audio.evaluate((element: HTMLAudioElement) => element.currentTime);
	await audio.evaluate((element) => {
		element.addEventListener('seeking', () => element.setAttribute('data-repositioned', 'true'), {
			once: true
		});
	});
	await play.click();
	await expect
		.poll(() => audio.evaluate((element: HTMLAudioElement) => element.currentTime))
		.toBeGreaterThan(pausedAt);
	await expect(audio).not.toHaveAttribute('data-repositioned', 'true');
});

test('all measured signals remain drawn while inspection focus changes', async ({ page }) => {
	await page.goto('/');
	const legend = page.getByRole('group', { name: 'Focus signal' });
	const field = page.locator('canvas[data-streams]');
	const streams = 'outputLatent,inputLatent,hidden';
	await expect(field).toHaveAttribute('data-streams', streams);
	const traces = legend.locator('svg path');
	const tracePaths = () => traces.evaluateAll((paths) => paths.map((path) => path.getAttribute('d')));
	await expect(traces).toHaveCount(3);
	const original = await tracePaths();
	expect(new Set(original).size).toBe(3);
	for (const name of ['Microphone', 'Hidden state', 'Voice']) {
		const button = legend.getByRole('button', { name, exact: true });
		await button.click();
		await expect(button).toHaveAttribute('aria-pressed', 'true');
		await expect(field).toHaveAttribute('data-streams', streams);
		expect(await tracePaths()).toEqual(original);
		const inspect = page.getByRole('button', { name: 'Inspect activation field' });
		await inspect.focus();
		await inspect.press('ArrowRight');
		await expect(page.locator('.field-value')).toContainText(name);
		await inspect.press('Escape');
	}
});
