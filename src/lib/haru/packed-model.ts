import manifest from './packed-model.json';

interface PackedFile {
	file: string;
	bytes: number;
	decodedBytes: number;
	layout: string;
	chunks: readonly string[];
}

// Pin the transport separately so existing caches of the original tensors still work.
export const packedModelBase = 'https://huggingface.co/mohsenvand/Haru-4B-ONNX/resolve/62b6995ce4d24695129077d7f3177fd2f59237bf/';
export const packedModelFiles: Readonly<Record<string, PackedFile>> = manifest.files;

function undoPlanes(block: Uint8Array<ArrayBuffer>) {
	const raw = new Uint8Array(block.length);
	const half = Math.ceil(raw.length / 2);
	for (let i = 0, j = 0; i < raw.length; i += 2, j++) raw[i] = block[j];
	for (let i = 1, j = half; i < raw.length; i += 2, j++) raw[i] = block[j];
	return raw;
}

export function restorePackedModel(
	body: ReadableStream<Uint8Array<ArrayBuffer>>,
	entry: Pick<PackedFile, 'decodedBytes' | 'layout' | 'chunks'>,
	blockBytes: number
) {
	let remaining = entry.decodedBytes;
	let block = new Uint8Array(Math.min(remaining, blockBytes));
	let offset = 0;
	let index = 0;
	const verify = new TransformStream<Uint8Array, Uint8Array>({
		async transform(input, controller) {
			let cursor = 0;
			while (cursor < input.length) {
				if (remaining === 0) throw new Error('Packed model exceeds its expected length.');
				const count = Math.min(block.length - offset, input.length - cursor);
				block.set(input.subarray(cursor, cursor + count), offset);
				offset += count;
				cursor += count;
				if (offset < block.length) continue;
				const raw = entry.layout === 'planes' ? undoPlanes(block) : block;
				const digest = await crypto.subtle.digest('SHA-256', raw);
				if (btoa(String.fromCharCode(...new Uint8Array(digest))) !== entry.chunks[index++]) {
					throw new Error('Packed model block failed its SHA-256 check.');
				}
				controller.enqueue(raw);
				remaining -= raw.length;
				block = new Uint8Array(Math.min(remaining, blockBytes));
				offset = 0;
			}
		},
		flush() {
			if (remaining || index !== entry.chunks.length) throw new Error('Incomplete packed model.');
		}
	});
	return body.pipeThrough(new DecompressionStream('gzip')).pipeThrough(verify);
}

export function decodePackedModel(path: string, body: ReadableStream<Uint8Array<ArrayBuffer>>) {
	const entry = packedModelFiles[path];
	if (!entry) throw new Error('Unknown packed model file.');
	return restorePackedModel(body, entry, manifest.blockBytes);
}
