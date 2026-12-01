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
	await page.getByRole('button', { name: 'Go to “What is your name?”' }).click();
	await expect(page.locator('.frame-data dd.token')).toHaveText('What');
	await page.getByRole('button', { name: 'Hidden state' }).click();
	await expect(page.getByRole('button', { name: 'Hidden state' })).toHaveAttribute('aria-pressed', 'true');
	expect(weights).toEqual([]);
});
