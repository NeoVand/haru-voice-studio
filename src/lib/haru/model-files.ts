import sizes from './model-files.json';

type ModelFetch = (input: string | URL, init?: RequestInit) => Promise<Response>;
type Report = (message: string, fraction: number | null) => void;
type FileEntry = [path: string, bytes: number];

// These exact external initializers share SHA-256 8ca7023a6d429c07807cce81639c6fe91691d77285e494b3585c8c63323de9e4.
const pinnedExport = 'https://huggingface.co/mohsenvand/Haru-4B-ONNX/resolve/bcd91dc1834d42f16ae454723e84baf6004c8deb/';
const embeddingTable = 'onnx/embed.onnx_data';
const outputTable = 'onnx/backbone.onnx_data_8';

/** Stream a model shard to an atomic file writer and reject truncated responses before commit. */
export async function saveModelFile(
	url: URL,
	bytes: number,
	handle: { createWritable(): Promise<WritableStream<Uint8Array>> },
	progress: (received: number) => void
) {
	const response = await fetch(url, { credentials: 'omit', cache: 'no-store' });
	if (!response.ok || !response.body) throw new Error(`Download returned HTTP ${response.status}.`);
	let received = 0;
	const counter = new TransformStream<Uint8Array, Uint8Array>({
		transform(chunk, controller) {
			received += chunk.byteLength;
			if (received > bytes) throw new Error('The file exceeds the expected size.');
			progress(received);
			controller.enqueue(chunk);
		},
		flush() {
			if (received !== bytes) throw new Error('The download ended before the file was complete.');
		}
	});
	// pipeTo aborts the writer on a network/length error. createWritable publishes on close.
	await response.body.pipeThrough(counter).pipeTo(await handle.createWritable());
}

async function directoryFor(base: URL) {
	const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(base.href));
	const id = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
	const root = await navigator.storage.getDirectory();
	const models = await root.getDirectoryHandle('haru-models', { create: true });
	return { directory: await models.getDirectoryHandle(id, { create: true }), id };
}

/**
 * A revision-specific cache in the browser's origin-private file system. The
 * worker is terminated when a session is cancelled, releasing its lock. A
 * subsequent session resumes at the first incomplete file.
 */
export async function hostedModelFetch(
	localDirectory: string,
	source: string,
	report: Report,
	manifest: Readonly<Record<string, number>> = sizes
): Promise<ModelFetch> {
	const remote = new URL(source.endsWith('/') ? source : source + '/');
	const local = new URL(localDirectory, self.location.origin).href;
	const shareTable = remote.href === pinnedExport && manifest[embeddingTable] === 635699200
		&& manifest[outputTable] === manifest[embeddingTable];
	const entries = Object.entries(manifest).filter(([path]) => !(shareTable && path === embeddingTable));
	const total = entries.reduce((sum, [, size]) => sum + size, 0);
	const files = new Map<string, File>();
	let canPersist = true;
	const prepare = async (directory: FileSystemDirectoryHandle) => {
		let saved = 0;
		const missing: FileEntry[] = [];
		for (const [path, bytes] of entries) {
			const handle = await directory.getFileHandle(encodeURIComponent(path), { create: true });
			const file = await handle.getFile();
			if (file.size === bytes) {
				files.set(path, file);
				saved += bytes;
			} else {
				missing.push([path, bytes]);
			}
		}
		if (!missing.length) return;
		const space = await navigator.storage.estimate();
		if (
			space.quota !== undefined &&
			space.usage !== undefined &&
			space.quota - space.usage < total - saved
		) {
			canPersist = false;
			return;
		}
		let lastUpdate = 0;
		for (const [path, bytes] of missing) {
			const handle = await directory.getFileHandle(encodeURIComponent(path));
			report('Downloading Haru', saved / total);
			try {
				await saveModelFile(new URL(path, remote), bytes, handle, (received) => {
					const now = performance.now();
					if (now - lastUpdate >= 150) {
						lastUpdate = now;
						report('Downloading Haru', (saved + received) / total);
					}
				});
			} catch (cause) {
				if (cause instanceof DOMException && cause.name === 'QuotaExceededError') {
					canPersist = false;
					return;
				}
				const detail = cause instanceof Error ? cause.message : 'The connection was interrupted.';
				throw new Error(
					`Could not download ${path.split('/').pop()}. ${detail} Start again to resume.`,
					{ cause }
				);
			}
			files.set(path, await handle.getFile());
			saved += bytes;
		}
		report('Download complete', 1);
	};
	report('Checking model cache', null);
	let cache: Awaited<ReturnType<typeof directoryFor>> | undefined;
	try {
		cache = await directoryFor(remote);
	} catch {
		// Private browsing and managed browsers may disable persistent storage.
		canPersist = false;
	}
	if (cache) {
		const { directory, id } = cache;
		if (navigator.locks) {
			await navigator.locks.request('haru-model-' + id, () => prepare(directory));
		} else {
			await prepare(directory);
		}
	}
	if (!canPersist) report('Streaming Haru without a disk cache', null);
	return async (input, init) => {
		const url = new URL(input, self.location.origin);
		if (!url.href.startsWith(local)) return fetch(input, init);
		const path = url.href.slice(local.length);
		if (!Object.hasOwn(manifest, path)) return new Response(null, { status: 404 });
		const file = files.get(shareTable && path === embeddingTable ? outputTable : path);
		if (!file) return fetch(new URL(path, remote), { ...init, credentials: 'omit' });
		return new Response(file, {
			headers: {
				'content-length': String(file.size),
				'content-type': path.endsWith('.json') ? 'application/json' : 'application/octet-stream'
			}
		});
	};
}
