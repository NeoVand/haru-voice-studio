import { defineConfig } from 'vitest/config';
import { playwright } from '@vitest/browser-playwright';
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';

const pagesAssets = process.env.HARU_PAGES_ASSETS;
const pagesBase = process.env.HARU_PAGES_BASE || '';
if (pagesBase && !/^\/[\w.-]+$/.test(pagesBase)) {
	throw new Error('HARU_PAGES_BASE must be a root-relative repository path, such as /haru-voice-studio.');
}

export default defineConfig({
	plugins: [
		sveltekit({
			compilerOptions: {
				// Force runes mode for the project, except for libraries. Can be removed in svelte 6.
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			...(pagesAssets && {
				files: { assets: pagesAssets },
				outDir: '.svelte-kit-pages',
				paths: { base: pagesBase as '' | `/${string}`, relative: false }
			}),
			adapter: adapter(pagesAssets ? { pages: 'build-pages' } : undefined)
		})
	],
	test: {
		expect: { requireAssertions: true },
		projects: [
			{
				extends: './vite.config.ts',
				test: {
					name: 'client',
					browser: {
						enabled: true,
						provider: playwright(),
						instances: [{ browser: 'chromium', headless: true }]
					},
					include: ['src/**/*.svelte.{test,spec}.{js,ts}'],
					exclude: ['src/lib/server/**']
				}
			},

			{
				extends: './vite.config.ts',
				test: {
					name: 'server',
					environment: 'node',
					include: ['src/**/*.{test,spec}.{js,ts}'],
					exclude: ['src/**/*.svelte.{test,spec}.{js,ts}']
				}
			}
		]
	}
});
