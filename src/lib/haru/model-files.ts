import sizes from './model-files.json';
import { decodePackedModel, packedModelBase, packedModelFiles } from './packed-model';

type ModelFetch = (input: string | URL, init?: RequestInit) => Promise<Response>;
type Report = (message: string, fraction: number | null) => void;
type MissingFile = { path: string; bytes: number; handle: FileSystemFileHandle };
const downloadConcurrency = 3;

// These exact external initializers share SHA-256 8ca7023a6d429c07807cce81639c6fe91691d77285e494b3585c8c63323de9e4.
const pinnedExport = 'https://huggingface.co/mohsenvand/Haru-4B-ONNX/resolve/bcd91dc1834d42f16ae454723e84baf6004c8deb/';
const embeddingTable = 'onnx/embed.onnx_data';
const outputTable = 'onnx/backbone.onnx_data_8';
type CodecPack = { file: string; bytes: number; decodedBytes: number; blocks: number; sha256: string };
const codecPacks: Readonly<Record<string, CodecPack>> = {
	'onnx/encoder.onnx_data': {
		file: 'transport/experimental-codec-q4-v1/encoder.onnx_data.hcq4',
		bytes: 199237492, decodedBytes: sizes['onnx/encoder.onnx_data'], blocks: 374,
		sha256: '8e23c6ce1a79d4f411b94afa7feefd7cadebba9262405a0224a4ea238658eb43'
	},
	'onnx/decoder.onnx_data': {
		file: 'transport/experimental-codec-q4-v1/decoder.onnx_data.hcq4',
		bytes: 199237532, decodedBytes: sizes['onnx/decoder.onnx_data'], blocks: 375,
		sha256: '8c2c0720c84da4fb9e86a8a5493a0f008f98f254924b25a4c6a6b6ba1b1ff1c3'
	}
};

/** Stream a model shard to an atomic file writer and reject truncated responses before commit. */
export async function saveModelFile(
	url: URL,
	bytes: number,
	handle: { createWritable(): Promise<WritableStream<Uint8Array>> },
	progress: (received: number) => void,
	signal?: AbortSignal,
	fetchFile: (url: URL, init: RequestInit) => Promise<Response> = fetch
) {
	const response = await fetchFile(url, { credentials: 'omit', cache: 'no-store', signal });
	if (!response.ok || !response.body) {
		await response.body?.cancel();
		throw new Error(`Download returned HTTP ${response.status}.`);
	}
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
	let writer: WritableStream<Uint8Array>;
	try {
		writer = await handle.createWritable();
	} catch (cause) {
		await response.body.cancel(cause).catch(() => {});
		throw cause;
	}
	await response.body.pipeThrough(counter).pipeTo(writer, { signal });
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
	manifest: Readonly<Record<string, number>> = sizes,
	compactCodec = false
): Promise<ModelFetch> {
	const remote = new URL(source.endsWith('/') ? source : source + '/');
	const local = new URL(localDirectory, self.location.origin).href;
	const canDecode = remote.href === pinnedExport && typeof DecompressionStream === 'function';
	const codecFile = (path: string) => {
		const codec = codecPacks[path];
		return compactCodec && remote.href === pinnedExport && codec?.decodedBytes === manifest[path] ? codec : undefined;
	};
	const packedFile = (path: string) => {
		const packed = packedModelFiles[path];
		return canDecode && packed?.decodedBytes === manifest[path] ? packed : undefined;
	};
	const fetchFile = async (url: URL, init: RequestInit) => {
		const path = url.href.slice(remote.href.length);
		const codec = codecFile(path);
		if (codec) {
			const { decodeCodecPack } = await import('./codec-pack');
			const response = await fetch(new URL(codec.file, packedModelBase), init);
			if (response.status !== 200 || !response.body) {
				await response.body?.cancel();
				throw new Error(`The compact audio codec returned HTTP ${response.status}.`);
			}
			return new Response(decodeCodecPack(response.body, codec.decodedBytes, codec), {
				headers: { 'content-length': String(codec.decodedBytes), 'content-type': 'application/octet-stream' }
			});
		}
		const packed = packedFile(path);
		if (packed && (!init.method || init.method.toUpperCase() === 'GET') && !new Headers(init.headers).has('range')) {
			let response: Response | undefined;
			try {
				response = await fetch(new URL(packed.file, packedModelBase), init);
				if (response.status === 200 && response.body) {
					return new Response(decodePackedModel(path, response.body), {
						headers: {
							'content-length': String(packed.decodedBytes),
							'content-type': path.endsWith('.json') ? 'application/json' : 'application/octet-stream'
						}
					});
				}
			} catch {
				init.signal?.throwIfAborted();
			}
			// The original pinned file remains available if the transport mirror is offline.
			await response?.body?.cancel().catch(() => {});
		}
		return fetch(url, init);
	};
	const shareTable = remote.href === pinnedExport && manifest[embeddingTable] === 635699200
		&& manifest[outputTable] === manifest[embeddingTable];
	const entries = Object.entries(manifest).filter(([path]) => !(shareTable && path === embeddingTable));
	const total = entries.reduce((sum, [, size]) => sum + size, 0);
	const files = new Map<string, File>();
	let canPersist = true;
	const prepare = async (directory: FileSystemDirectoryHandle) => {
		let saved = 0;
		const missing: MissingFile[] = [];
		for (const [path, bytes] of entries) {
			const cacheKey = codecFile(path)?.file ?? path;
			const handle = await directory.getFileHandle(encodeURIComponent(cacheKey), { create: true });
			const file = await handle.getFile();
			if (file.size === bytes) {
				files.set(path, file);
				saved += bytes;
			} else {
				missing.push({ path, bytes, handle });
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
		// Start the longest transfers first so a single large shard cannot dominate the tail.
		const transferBytes = ({ path, bytes }: MissingFile) => (codecFile(path) ?? packedFile(path))?.bytes ?? bytes;
		missing.sort((a, b) => transferBytes(b) - transferBytes(a));
		const controller = new AbortController();
		let next = 0;
		let receivedTotal = saved;
		let lastUpdate = performance.now();
		report('Downloading Haru', saved / total);
		async function fillCache() {
			while (next < missing.length && !controller.signal.aborted) {
				const { path, bytes, handle } = missing[next++];
				let receivedBefore = 0;
				try {
					await saveModelFile(new URL(path, remote), bytes, handle, (received) => {
						receivedTotal += received - receivedBefore;
						receivedBefore = received;
						const now = performance.now();
						if (now - lastUpdate >= 150) {
							lastUpdate = now;
							report('Downloading Haru', receivedTotal / total);
						}
					}, controller.signal, fetchFile);
					files.set(path, await handle.getFile());
				} catch (cause) {
					if (controller.signal.aborted) return;
					const detail = cause instanceof Error ? cause.message : 'The connection was interrupted.';
					controller.abort(cause instanceof DOMException && cause.name === 'QuotaExceededError'
						? cause : new Error(`Could not download ${path}. ${detail} Start again to resume.`, { cause }));
				}
			}
		}
		// Every pipe must finish or abort before releasing the cross-tab cache lock.
		await Promise.all(Array.from({ length: Math.min(downloadConcurrency, missing.length) }, fillCache));
		controller.signal.throwIfAborted();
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
		try {
			if (navigator.locks) {
				await navigator.locks.request('haru-model-' + id, () => prepare(directory));
			} else {
				await prepare(directory);
			}
		} catch (cause) {
			if (!(cause instanceof DOMException && cause.name === 'QuotaExceededError')) throw cause;
			canPersist = false;
		}
	}
	if (!canPersist) report('Streaming Haru without a disk cache', null);
	return async (input, init) => {
		const url = new URL(input, self.location.origin);
		if (!url.href.startsWith(local)) return fetch(input, init);
		const path = url.href.slice(local.length);
		if (!Object.hasOwn(manifest, path)) return new Response(null, { status: 404 });
		const canonical = shareTable && path === embeddingTable ? outputTable : path;
		const codec = codecFile(canonical);
		if (codec) {
			const method = init?.method?.toUpperCase() ?? 'GET';
			if (method === 'HEAD') {
				return new Response(null, { headers: { 'content-length': String(codec.decodedBytes), 'content-type': 'application/octet-stream' } });
			}
			if (method !== 'GET') return new Response(null, { status: 405, headers: { allow: 'GET, HEAD' } });
			if (new Headers(init?.headers).has('range')) {
				return new Response(null, { status: 416, headers: { 'content-range': `bytes */${codec.decodedBytes}` } });
			}
		}
		const file = files.get(canonical);
		if (!file) return fetchFile(new URL(canonical, remote), { ...init, credentials: 'omit' });
		return new Response(file, {
			headers: {
				'content-length': String(file.size),
				'content-type': path.endsWith('.json') ? 'application/json' : 'application/octet-stream'
			}
		});
	};
}
