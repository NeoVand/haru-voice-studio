import { afterEach, describe, expect, it, vi } from 'vitest';
import { hostedModelFetch, saveModelFile } from './model-files';

afterEach(() => vi.unstubAllGlobals());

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
		const source = 'https://huggingface.co/mohsenvand/Haru-4B-ONNX/resolve/bcd91dc1834d42f16ae454723e84baf6004c8deb/';
		const local = 'https://studio.test/models/haru-4b/';
		const shared = new File(['vocabulary'], 'weight');
		Object.defineProperty(shared, 'size', { value: 635699200 });
		const getFileHandle = vi.fn(() => Promise.resolve({ getFile: () => Promise.resolve(shared) }));
		const directory = { getFileHandle };
		const models = { getDirectoryHandle: () => Promise.resolve(directory) };
		const root = { getDirectoryHandle: () => Promise.resolve(models) };
		vi.stubGlobal('self', { location: new URL(local) });
		vi.stubGlobal('navigator', { storage: { getDirectory: () => Promise.resolve(root) } });
		const paths = ['onnx/embed.onnx_data', 'onnx/backbone.onnx_data_8'];
		const fetchModel = await hostedModelFetch(local, source, () => {}, Object.fromEntries(paths.map((path) => [path, shared.size])));
		for (const path of paths) expect(await (await fetchModel(local + path)).text()).toBe('vocabulary');
		expect(getFileHandle).toHaveBeenCalledExactlyOnceWith(encodeURIComponent(paths[1]), { create: true });
	});
});
