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
	await page.getByText('Session details', { exact: true }).click();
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
	await page.getByRole('button', { name: 'State change', exact: true }).click();
	await expect(page.getByRole('button', { name: 'State change', exact: true })).toHaveAttribute('aria-pressed', 'true');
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

test('the example connects a measured hidden-state change with the audible voice at that instant', async ({ page }) => {
	await page.goto('/');
	const largest = page.getByRole('button', { name: /Largest shift/ });
	await expect(largest).toContainText('85.5%');
	await expect(largest).toContainText(/both quiet/i);
	await page.getByRole('button', { name: /Peak during Haru’s voice/ }).click();
	await expect(page.getByRole('slider', { name: 'Example trace position' })).toHaveValue('64');
	const readout = page.locator('.score-readout output');
	await expect(readout).toContainText('77.9%');
	await expect(readout).toContainText('Group 7');
	await expect(readout).toContainText('Can you hear me?');
	const phrase = readout.locator('.nearby-line');
	for (const width of [1440, 320]) {
		await page.setViewportSize({ width, height: 900 });
		expect(await phrase.evaluate((node) => node.scrollWidth <= node.clientWidth + 1)).toBe(true);
	}
	await expect(page.getByRole('button', { name: 'Unpin score reading' })).toHaveAttribute('aria-pressed', 'true');
});

test('the score keeps all three lanes while inspecting raw values on a shared clock', async ({ page }) => {
	await page.addInitScript(() => {
		// eslint-disable-next-line @typescript-eslint/unbound-method -- the wrapper forwards the original canvas context with apply.
		const clear = CanvasRenderingContext2D.prototype.clearRect;
		CanvasRenderingContext2D.prototype.clearRect = function (...args) {
			if (this.canvas.closest('.score-paper')) {
				this.canvas.dataset.paintPass = String(Number(this.canvas.dataset.paintPass ?? 0) + 1);
			}
			clear.apply(this, args);
		};
	});
	await page.goto('/');
	const legend = page.getByRole('group', { name: 'Inspect signal' });
	const canvas = page.locator('.score-paper canvas');
	const layers = 'outputRms,inputRms,hidden';
	await expect(canvas).toHaveAttribute('data-streams', layers);
	const scorePixels = () => canvas.evaluate((node: HTMLCanvasElement) => node.toDataURL());
	const first = await scorePixels();
	const paints = await canvas.getAttribute('data-paint-pass');
	expect(Number(paints)).toBeGreaterThan(0);
	const readout = page.locator('.score-readout output');
	for (const name of ['Microphone', 'State change', 'Voice']) {
		const button = legend.getByRole('button', { name, exact: true });
		await button.click();
		await expect(button).toHaveAttribute('aria-pressed', 'true');
		await expect(readout).toContainText(name);
		await expect(canvas).toHaveAttribute('data-streams', layers);
		const inspect = page.getByRole('button', { name: 'Inspect conversation score' });
		await inspect.press('ArrowRight');
		await expect(page.getByRole('button', { name: 'Unpin score reading' })).toHaveAttribute(
			'aria-pressed',
			'true'
		);
		await page.keyboard.press('Escape');
	}
	const slider = page.getByRole('slider', { name: 'Example trace position' });
	await slider.press('End');
	await expect(slider).toHaveValue('120');
	await expect(readout).toContainText('F120');
	expect(await scorePixels()).toBe(first);
	await expect(canvas).toHaveAttribute('data-paint-pass', paints!);
});
