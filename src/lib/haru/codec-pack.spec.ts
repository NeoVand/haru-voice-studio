import { createHash } from 'node:crypto';
import { describe, expect, it, vi } from 'vitest';
import { decodeCodecPack } from './codec-pack';

const magic = Buffer.from('HQ41');
const raw = Buffer.from([13, 0, 248]); // Leave the next header unaligned.
function record(stride: number, payload: Uint8Array, restored: Uint8Array) {
	const header = Buffer.alloc(40);
	header.writeUInt32LE(restored.length, 0);
	header.writeUInt32LE(stride, 4);
	createHash('sha256').update(restored).digest().copy(header, 8);
	return Buffer.concat([header, payload]);
}

function buffered(bytes: Uint8Array, outputSize: number, index?: { blocks: number; sha256: string }) {
	let position = 0;
	const stream = new ReadableStream<Uint8Array>({
		pull(controller) {
			if (position >= bytes.length) return controller.close();
			const next = Math.min(bytes.length, position + 3);
			controller.enqueue(bytes.subarray(position, next));
			position = next;
		}
	});
	return new Response(decodeCodecPack(stream, outputSize, index)).arrayBuffer();
}

describe('packed Q4 codec', () => {
	it.each([1, 2, 3])('restores mixed raw and Q4 blocks across fragmented reads, stride %s', async (stride) => {
		const records = Buffer.alloc(Math.ceil(stride / 2) * 37);
		const restored = Buffer.alloc(stride * 64);
		const expected = new DataView(restored.buffer, restored.byteOffset, restored.length);
		const scaleBits = [0x3555, 0x0003, 0x3c01]; // Rounding, subnormal and tie cases.
		for (let column = 0; column < stride; column++) {
			const pair = (column >> 1) * 37;
			const side = column & 1;
			const zero = 3 + 3 * column;
			records.writeUInt16LE(scaleBits[column], pair + 2 * side);
			records[pair + 4] |= zero << (4 * side);
			const scale = new DataView(records.buffer, records.byteOffset).getFloat16(pair + 2 * side, true);
			for (let row = 0; row < 32; row++) {
				const code = (row + column) & 15;
				records[pair + 5 + 16 * side + (row >> 1)] |= code << (4 * (row & 1));
				expected.setFloat16(2 * (row * stride + column), scale * (code - zero), true);
			}
		}
		const bytes = Buffer.concat([magic, record(0, raw, raw), record(stride, records, restored)]);
		const output = Buffer.from(await buffered(bytes, raw.length + restored.length));
		expect(output).toEqual(Buffer.concat([raw, restored]));
	});

	it('rejects a truncated payload, bad digest, unexpected tail and oversized block', async () => {
		const bytes = Buffer.concat([magic, record(0, raw, raw)]);
		await expect(buffered(bytes.subarray(0, -1), 3)).rejects.toThrow('Truncated');
		await expect(buffered(Buffer.concat([bytes, raw]), 3)).rejects.toThrow('Unexpected bytes');
		const corrupted = Buffer.from(bytes);
		corrupted[12] ^= 1;
		await expect(buffered(corrupted, 3)).rejects.toThrow('Damaged');
		bytes.writeUInt32LE(0xffffffff, 4);
		await expect(buffered(bytes, 0xffffffff)).rejects.toThrow('Invalid Q4 codec block');
	});

	it('authenticates block order and count against a trusted index', async () => {
		const first = record(0, raw, raw);
		const second = record(0, magic, magic);
		const sha256 = createHash('sha256').update(first.subarray(0, 40)).update(second.subarray(0, 40)).digest('hex');
		const index = { blocks: 2, sha256 };
		const bytes = Buffer.concat([magic, first, second]);
		expect(Buffer.from(await buffered(bytes, 7, index))).toEqual(Buffer.concat([raw, magic]));
		await expect(buffered(Buffer.concat([magic, second, first]), 7, index)).rejects.toThrow('block order');
		await expect(buffered(bytes, 7, { blocks: 1, sha256 })).rejects.toThrow('header count');
	});

	it('cancels a partial upstream read when the consumer stops', async () => {
		const cancel = vi.fn();
		const source = new ReadableStream<Uint8Array>({
			start(controller) { controller.enqueue(magic); },
			cancel
		});
		const reader = decodeCodecPack(source, 64).getReader();
		const pending = reader.read();
		await reader.cancel('stop');
		expect((await pending).done).toBe(true);
		expect(cancel).toHaveBeenCalledWith('stop');
		expect(source.locked).toBe(false);
	});
});
