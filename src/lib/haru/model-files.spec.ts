import { gzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { hostedModelFetch, saveModelFile } from './model-files';
import { packedModelBase } from './packed-model';
import * as codec from './codec-pack';
import { HaruEngine, type EngineRequest } from './engine';
import { defaultSettings } from './settings';

vi.mock('$app/paths', () => ({ resolve: () => '/' }));
vi.mock('./model-files.json', () => ({
	default: { 'onnx/encoder.onnx_data': 16, 'onnx/decoder.onnx_data': 16 }
}));

// Exercise the real gzip, hash, routing and storage code with a 256-byte shard.
vi.mock('./packed-model.json', () => ({
	default: {
		blockBytes: 1024,
		files: { weights: {
			file: 'transport/weights.gz', bytes: 27, decodedBytes: 256, layout: 'plain',
			chunks: ['VpsuBbP4gYY4Ni80Uz5su2L1lMg9M/QwZu0QVlm78Bc=']
		} }
	}
}));

afterEach(() => {
	vi.unstubAllGlobals();
	vi.unstubAllEnvs();
	vi.restoreAllMocks();
});

const local = 'https://studio.test/models/haru-4b/';
const source = 'https://example.test/pinned/';
const pinnedSource = 'https://huggingface.co/mohsenvand/Haru-4B-ONNX/resolve/bcd91dc1834d42f16ae454723e84baf6004c8deb/';

function memoryCache(beforeCommit?: (path: string) => void) {
	const files = new Map<string, File>();
	const directory = {
		getFileHandle: (name: string) => {
			const path = decodeURIComponent(name);
			return Promise.resolve({
				getFile: () => Promise.resolve(files.get(path) ?? new File([], name)),
				createWritable: () => {
					const parts: Uint8Array<ArrayBuffer>[] = [];
					return Promise.resolve(new WritableStream<Uint8Array>({
						write(chunk) { parts.push(chunk.slice()); },
						close() {
							beforeCommit?.(path);
							files.set(path, new File(parts, name));
						}
					}));
				}
			});
		}
	};
	const models = { getDirectoryHandle: () => Promise.resolve(directory) };
	vi.stubGlobal('self', { location: new URL(local) });
	vi.stubGlobal('navigator', {
		storage: {
			getDirectory: () => Promise.resolve({ getDirectoryHandle: () => Promise.resolve(models) }),
			estimate: () => Promise.resolve({ quota: 1000, usage: 0 })
		}
	});
	return files;
}

describe('caching a model download', () => {
	const url = new URL('https://example.test/pinned/onnx/weights');
	function destination() {
		const close = vi.fn();
		const abort = vi.fn();
		const handle = {
			createWritable: () => Promise.resolve(new WritableStream<Uint8Array>({ close, abort }))
		};
		return { close, abort, handle };
	}

	it('commits a complete file and reports the number of received bytes', async () => {
		vi.stubGlobal('fetch', () => Promise.resolve(new Response(Uint8Array.of(1, 2, 3))));
		const { close, abort, handle } = destination();
		const progress = vi.fn();
		await saveModelFile(url, 3, handle, progress);
		expect(progress).toHaveBeenCalledWith(3);
		expect(close).toHaveBeenCalledOnce();
		expect(abort).not.toHaveBeenCalled();
	});

	it.each([2, 4])('aborts a 3-byte download containing %s bytes', async (length) => {
		vi.stubGlobal('fetch', () => Promise.resolve(new Response(new Uint8Array(length))));
		const { close, abort, handle } = destination();
		await expect(saveModelFile(url, 3, handle, vi.fn())).rejects.toThrow();
		expect(abort).toHaveBeenCalledOnce();
		expect(close).not.toHaveBeenCalled();
	});

	it('serves the input and output vocabulary from one cached file at the pinned revision', async () => {
		const shared = new File(['vocabulary'], 'weight');
		Object.defineProperty(shared, 'size', { value: 635699200 });
		const getFileHandle = vi.fn(() => Promise.resolve({ getFile: () => Promise.resolve(shared) }));
		const directory = { getFileHandle };
		const models = { getDirectoryHandle: () => Promise.resolve(directory) };
		const root = { getDirectoryHandle: () => Promise.resolve(models) };
		vi.stubGlobal('self', { location: new URL(local) });
		vi.stubGlobal('navigator', { storage: { getDirectory: () => Promise.resolve(root) } });
		const paths = ['onnx/embed.onnx_data', 'onnx/backbone.onnx_data_8'];
		const fetchModel = await hostedModelFetch(local, pinnedSource, () => {}, Object.fromEntries(paths.map((path) => [path, shared.size])));
		for (const path of paths) expect(await (await fetchModel(local + path)).text()).toBe('vocabulary');
		expect(getFileHandle).toHaveBeenCalledExactlyOnceWith(encodeURIComponent(paths[1]), { create: true });
	});

	it('streams at most three shards, reports aggregate progress, and starts with the longest transfers', async () => {
		memoryCache();
		const manifest: Record<string, number> = { small: 1, a: 6, b: 5, c: 4, d: 3 };
		let inFlight = 0, peak = 0, tick = 0;
		const started: string[] = [];
		vi.spyOn(performance, 'now').mockImplementation(() => tick += 200);
		vi.stubGlobal('fetch', (url: URL) => {
			const path = url.pathname.split('/').pop()!;
			started.push(path);
			peak = Math.max(peak, ++inFlight);
			return new Response(new ReadableStream({
				start(controller) {
					const length = manifest[path];
					controller.enqueue(new Uint8Array(1));
					setTimeout(() => {
						if (length > 1) controller.enqueue(new Uint8Array(length - 1));
						controller.close();
						inFlight--;
					}, 5);
				}
			}));
		});
		const progress: number[] = [];
		const fetchModel = await hostedModelFetch(local, source, (_, fraction) => {
			if (fraction !== null) progress.push(fraction);
		}, manifest);
		expect(started).toEqual(['a', 'b', 'c', 'd', 'small']);
		expect(peak).toBe(3);
		expect(progress).toEqual([...progress].sort((a, b) => a - b));
		expect(progress).toContain(3 / 19);
		expect(progress.at(-1)).toBe(1);
		for (const [name, size] of Object.entries(manifest)) {
			expect((await (await fetchModel(local + name)).arrayBuffer()).byteLength).toBe(size);
		}
	});

	it('aborts unfinished siblings on failure and retries only uncommitted shards', async () => {
		const files = memoryCache();
		const manifest: Record<string, number> = { done: 5, slow: 4, fail: 3, later: 2 };
		const cancelled = vi.fn();
		const requests: string[] = [];
		let retry = false;
		vi.stubGlobal('fetch', (url: URL) => {
			const name = url.pathname.split('/').pop()!;
			requests.push(name);
			if (retry || name === 'done') return new Response(new Uint8Array(manifest[name]));
			if (name === 'fail') return new Response(new ReadableStream({ start(controller) {
				setTimeout(() => controller.error(new Error('connection lost')), 10);
			} }));
			return new Response(new ReadableStream({ cancel() { cancelled(name); } }));
		});
		await expect(hostedModelFetch(local, source, vi.fn(), manifest)).rejects.toThrow('Could not download fail');
		expect(cancelled).toHaveBeenCalledWith('slow');
		expect([...files.keys()]).toEqual(['done']);
		requests.length = 0;
		retry = true;
		await hostedModelFetch(local, source, vi.fn(), manifest);
		expect(requests.sort()).toEqual(['fail', 'later', 'slow']);
		expect(files.size).toBe(4);
	});

	it('returns the streaming fallback and preserves completed files after an out-of-space error', async () => {
		const files = memoryCache((path) => {
			if (path === 'overflow') throw new DOMException('full', 'QuotaExceededError');
		});
		files.set('cached', new File(['x'], 'cached'));
		const request = vi.fn(() => Promise.resolve(new Response('yy')));
		vi.stubGlobal('fetch', request);
		const report = vi.fn();
		const fetchModel = await hostedModelFetch(local, source, report, { cached: 1, overflow: 2 });
		expect(report).toHaveBeenCalledWith('Streaming Haru without a disk cache', null);
		expect(await (await fetchModel(local + 'cached')).text()).toBe('x');
		expect(await (await fetchModel(local + 'overflow')).text()).toBe('yy');
		expect(request).toHaveBeenCalledTimes(2);
	});
});

describe('hosted lossless transport', () => {
	const raw = 'haru'.repeat(64);
	const manifest = { weights: raw.length };
	const pack = new URL('transport/weights.gz', packedModelBase);
	const original = new URL('weights', pinnedSource);

	it('commits verified original bytes and reuses them without another network request', async () => {
		const files = memoryCache();
		const request = vi.fn(() => Promise.resolve(new Response(gzipSync(raw))));
		vi.stubGlobal('fetch', request);
		await hostedModelFetch(local, pinnedSource, vi.fn(), manifest);
		const warm = await hostedModelFetch(local, pinnedSource, vi.fn(), manifest);
		expect(request).toHaveBeenCalledExactlyOnceWith(pack, expect.anything());
		expect(await files.get('weights')?.text()).toBe(raw);
		expect(await (await warm(local + 'weights')).text()).toBe(raw);
	});

	it('rejects a damaged pack before committing it', async () => {
		const files = memoryCache();
		vi.stubGlobal('fetch', () => Promise.resolve(new Response(gzipSync('x'.repeat(raw.length)))));
		await expect(hostedModelFetch(local, pinnedSource, vi.fn(), manifest)).rejects.toThrow('SHA-256');
		expect(files.has('weights')).toBe(false);
	});

	it('streams a verified pack without OPFS and sends partial or HEAD requests to the original', async () => {
		vi.stubGlobal('self', { location: new URL(local) });
		vi.stubGlobal('navigator', {});
		const request = vi.fn(() => Promise.resolve(new Response(gzipSync(raw))));
		vi.stubGlobal('fetch', request);
		const read = await hostedModelFetch(local, pinnedSource, vi.fn(), manifest);
		const response = await read(local + 'weights');
		expect(await response.text()).toBe(raw);
		expect(response.headers.get('content-length')).toBe(String(raw.length));
		expect(request).toHaveBeenLastCalledWith(pack, expect.anything());
		for (const init of [{ headers: { range: 'bytes=0-3' } }, { method: 'HEAD' }]) {
			await read(local + 'weights', init);
			expect(request).toHaveBeenLastCalledWith(original, { ...init, credentials: 'omit' });
		}
	});

	it('falls back to the original shard when the transport is unavailable', async () => {
		memoryCache();
		const request = vi.fn<(url: URL, init: RequestInit) => Promise<Response>>()
			.mockResolvedValueOnce(new Response(null, { status: 503 }))
			.mockResolvedValueOnce(new Response(raw));
		vi.stubGlobal('fetch', request);
		const read = await hostedModelFetch(local, pinnedSource, vi.fn(), manifest);
		expect(request.mock.calls.map(([url]) => url)).toEqual([pack, original]);
		expect(await (await read(local + 'weights')).text()).toBe(raw);
	});

	it('keeps using the original URL when gzip, revision or shard length differ', async () => {
		vi.stubGlobal('self', { location: new URL(local) });
		vi.stubGlobal('navigator', {});
		const request = vi.fn(() => Promise.resolve(new Response(raw)));
		vi.stubGlobal('fetch', request);
		for (const [base, bytes] of [[source, raw.length], [pinnedSource, 1]] as const) {
			const read = await hostedModelFetch(local, base, vi.fn(), { weights: bytes });
			await read(local + 'weights');
			expect(request).toHaveBeenLastCalledWith(new URL('weights', base), expect.anything());
		}
		vi.stubGlobal('DecompressionStream', undefined);
		const read = await hostedModelFetch(local, pinnedSource, vi.fn(), manifest);
		await read(local + 'weights');
		expect(request).toHaveBeenLastCalledWith(original, expect.anything());
		expect(request).toHaveBeenCalledTimes(3);
	});
});

describe('switching between original and compact audio codecs', () => {
	const encoder = 'onnx/encoder.onnx_data', decoder = 'onnx/decoder.onnx_data';
	const manifest = { [encoder]: 16, [decoder]: 16, shared: 3 };
	const directory = 'transport/experimental-codec-q4-v1/';
	const compact = (path: string) => new URL(directory + path.slice(5) + '.hcq4', packedModelBase);

	it('fetches only the two codec shards on a profile change and retains the originals', async () => {
		memoryCache();
		const raw = Buffer.from('compact model Q4');
		const header = Buffer.alloc(40);
		header.writeUInt32LE(raw.length);
		createHash('sha256').update(raw).digest().copy(header, 8);
		const payload = Buffer.concat([Buffer.from('HQ41'), header, raw]);
		const index = { blocks: 1, sha256: createHash('sha256').update(header).digest('hex') };
		const decode = codec.decodeCodecPack;
		const spy = vi.spyOn(codec, 'decodeCodecPack').mockImplementation((input, length) => decode(input, length, index));
		const request = vi.fn((url: URL) => Promise.resolve(new Response(
			url.href.endsWith('.hcq4') ? payload : url.href.endsWith('/shared') ? 'abc' : 'original weights'
		)));
		vi.stubGlobal('fetch', request);
		const load = (compact = false) => hostedModelFetch(local, pinnedSource, vi.fn(), manifest, compact);
		const original = await load();
		expect(await (await original(local + encoder)).text()).toBe('original weights');
		expect(request).toHaveBeenCalledTimes(3);
		request.mockClear();
		const smaller = await load(true);
		expect(request.mock.calls.map(([url]) => url.href).sort()).toEqual([compact(encoder).href, compact(decoder).href].sort());
		expect(spy).toHaveBeenCalledWith(expect.anything(), 16, expect.objectContaining({ blocks: 374, sha256: '8e23c6ce1a79d4f411b94afa7feefd7cadebba9262405a0224a4ea238658eb43' }));
		expect(spy).toHaveBeenCalledWith(expect.anything(), 16, expect.objectContaining({ blocks: 375, sha256: '8c2c0720c84da4fb9e86a8a5493a0f008f98f254924b25a4c6a6b6ba1b1ff1c3' }));
		expect(await (await smaller(local + encoder)).text()).toBe(raw.toString());
		request.mockClear();
		const restored = await load();
		const again = await load(true);
		expect(await (await restored(local + decoder)).text()).toBe('original weights');
		expect(await (await again(local + decoder)).text()).toBe(raw.toString());
		expect(await (await again(local + 'shared')).text()).toBe('abc');
		expect(request).not.toHaveBeenCalled();
	});

	it('answers HEAD, rejects Range, and never returns original weights for unavailable compact files', async () => {
		vi.stubGlobal('self', { location: new URL(local) });
		vi.stubGlobal('navigator', {});
		const request = vi.fn(() => Promise.resolve(new Response(null, { status: 503 })));
		vi.stubGlobal('fetch', request);
		const read = await hostedModelFetch(local, pinnedSource, vi.fn(), manifest, true);
		const head = await read(local + encoder, { method: 'HEAD' });
		expect(head.headers.get('content-length')).toBe('16');
		expect(head.body).toBeNull();
		expect((await read(local + encoder, { headers: { range: 'bytes=0-1' } })).status).toBe(416);
		expect(request).not.toHaveBeenCalled();
		await expect(read(local + encoder)).rejects.toThrow('compact audio codec returned HTTP 503');
		expect(request).toHaveBeenCalledExactlyOnceWith(compact(encoder), expect.anything());
	});

	it('leaves a custom export or mismatched shard size untouched', async () => {
		vi.stubGlobal('self', { location: new URL(local) });
		vi.stubGlobal('navigator', {});
		const request = vi.fn(() => Promise.resolve(new Response('other')));
		vi.stubGlobal('fetch', request);
		for (const [base, bytes] of [[source, 16], [pinnedSource, 32]] as const) {
			const read = await hostedModelFetch(local, base, vi.fn(), { [encoder]: bytes }, true);
			expect(await (await read(local + encoder)).text()).toBe('other');
			expect(request).toHaveBeenLastCalledWith(new URL(encoder, base), expect.anything());
		}
	});

	it('opens a new worker only when a hosted session changes codec', async () => {
		const terminate = vi.fn(), open = vi.fn();
		class WorkerStub {
			onmessage?: (event: MessageEvent) => void;
			constructor() { open(); }
			terminate = terminate;
			postMessage(request: EngineRequest) {
				if (request.kind === 'start') this.onmessage?.(new MessageEvent('message', { data: { kind: 'frame' } }));
			}
		}
		vi.stubGlobal('Worker', WorkerStub);
		vi.stubGlobal('document', { baseURI: local });
		vi.stubEnv('VITE_HARU_MODEL_BASE_URL', pinnedSource);
		const engine = new HaruEngine(vi.fn());
		for (const compactCodec of [false, false, true, true, false]) {
			await engine.start({ ...defaultSettings(), compactCodec });
			await engine.resetConversation();
		}
		expect(open).toHaveBeenCalledTimes(3);
		expect(terminate).toHaveBeenCalledTimes(2);
		vi.stubEnv('VITE_HARU_MODEL_BASE_URL', '');
		const localEngine = new HaruEngine(vi.fn());
		for (const compactCodec of [false, true]) {
			await localEngine.start({ ...defaultSettings(), compactCodec });
			await localEngine.resetConversation();
		}
		expect(open).toHaveBeenCalledTimes(4);
		expect(terminate).toHaveBeenCalledTimes(2);
	});
});
