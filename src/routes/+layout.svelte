<script lang="ts">
	import { asset } from '$app/paths';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();
</script>

<svelte:head>
	<link rel="icon" href={asset('haru-mark.svg')} type="image/svg+xml" />
</svelte:head>

{@render children()}
