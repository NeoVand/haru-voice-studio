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
