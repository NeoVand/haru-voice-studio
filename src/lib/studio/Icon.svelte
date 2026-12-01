<script lang="ts" module>
	export type IconName =
		| 'studio' | 'transcript' | 'sliders' | 'mic' | 'mic-solid' | 'mic-off' | 'lock' | 'arrow-up-right'
		| 'cpu' | 'wave' | 'timer' | 'close' | 'globe' | 'chevron' | 'upload' | 'stop'
		| 'volume' | 'volume-off' | 'download' | 'copy' | 'check' | 'file' | 'info' | 'gear' | 'haru' | 'layers' | 'play' | 'pause';

	const paths: Record<IconName, string> = {
		gear: 'm10 2-.5 2.7-2.1 1.2-2.7-.8-2 3.5 2.1 1.8v2.5l-2.1 1.9 2 3.4 2.7-.8 2.1 1.2.5 2.7h4l.5-2.7 2.1-1.2 2.7.8 2-3.4-2.1-1.9v-2.5l2.1-1.8-2-3.5-2.7.8-2.1-1.2L14 2h-4Zm5.2 9.9a3.2 3.2 0 1 1-6.4 0 3.2 3.2 0 1 1 6.4 0Z',
		haru: 'M2 15c4 0 4-9 8-9s4 12 8 12c2 0 3-3 4-6M2 10c3 0 4-7 8-7 5 0 5 12 9 12 1.5 0 2-1.5 3-4M2 20c5 0 5-10 8-10s4 11 8 11c2 0 3.5-2.5 4-5',
		play: 'm7 4 13 8-13 8V4Z',
		pause: 'M7 5v14m10-14v14',
		layers: 'm2.5 8 9.5-5 9.5 5-9.5 5-9.5-5Zm1.2 4.9 8.3 4.4 8.3-4.4m-16.6 4.3 8.3 4.4 8.3-4.4',
		studio: 'M4 10v4m4-8v12m4-16v20m4-16v12m4-8v4',
		transcript: 'M20 14a3 3 0 0 1-3 3H9l-5 4V6a3 3 0 0 1 3-3h10a3 3 0 0 1 3 3v8ZM8 8h8M8 12h5',
		sliders: 'M4 7h9m4 0h3M4 17h3m4 0h9M13 5v4m-6 6v4',
		mic: 'M9 6a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0V6Zm-4 5v1a7 7 0 0 0 14 0v-1m-7 8v3m-3 0h6',
		'mic-solid': 'M4 10.8v1a8 8 0 0 0 16 0v-1M12 20v2.2M8.5 22.2h7',
		'mic-off': 'm3 3 18 18M9 9v3a3 3 0 0 0 5.1 2.1M9.8 3.8A3 3 0 0 1 15 6v4.5M5 11v1a7 7 0 0 0 12 4.9M19 11v1l-.1 1M12 19v3m-3 0h6',
		lock: 'M6 10h12a1 1 0 0 1 1 1v8a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2v-8a1 1 0 0 1 1-1Zm2 0V7a4 4 0 0 1 8 0v3m-4 5v2',
		'arrow-up-right': 'M7 17 17 7M8 7h9v9',
		cpu: 'M7 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Zm2 4h6v6H9V9ZM9 2v3m6-3v3m5 4h2m-2 6h2M9 19v3m6-3v3M2 9h3m-3 6h3',
		wave: 'M2 12h4l3-7 5 14 3-7h5',
		timer: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0Zm-9-5v5l3 2',
		close: 'm6 6 12 12m0-12L6 18',
		globe: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0Zm-18 0h18M12 3c-4 5-4 13 0 18 4-5 4-13 0-18Z',
		chevron: 'm8 10 4 4 4-4',
		upload: 'M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4',
		stop: 'M6 6h12v12H6Z',
		volume: 'M4 9h4l5-4v14l-5-4H4V9Zm12 0a4 4 0 0 1 0 6m2-9a8 8 0 0 1 0 12',
		'volume-off': 'M4 9h4l5-4v14l-5-4H4V9Zm12 0 6 6m0-6-6 6',
		download: 'M12 3v13m-5-5 5 5 5-5M4 17v3h16v-3',
		copy: 'M8 8h12v13H8zM4 16H3V3h12v1',
		check: 'm4 12 5 5L20 6',
		file: 'M5 3h9l5 5v13H5V3Zm9 0v6h5',
		info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v6m0-10v.4'
	};
</script>

<script lang="ts">
	let { name, size = 18 }: { name: IconName; size?: number } = $props();
</script>

<svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
	{#if name === 'mic-solid'}<rect x="8" y="1" width="8" height="15.5" rx="4" stroke="none" fill="currentColor" />{/if}
	<path d={paths[name]} />
</svg>
