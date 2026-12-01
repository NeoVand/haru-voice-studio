/** Stream the experimental Q4 codec into its existing FP16 graph layout. The
 * format is produced by scripts/pack_codec_transport.py. Both shard names
 * must have a separate cache namespace from the full-precision model.
 */
const maxBlock = 2 * 1024 * 1024;
const productTable = new Uint16Array(0x7c00 * 16);
const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

// FP16 scale times an integer in [0,15], rounded once to IEEE binary16.
// The significand product is exact in 15 bits. Ties round to even.
function fillProducts(bits: number, base: number) {
	const exponent = bits >>> 10;
	if (exponent >= 31 || bits === 0) throw new Error('Invalid Q4 scale.');
	const significand = (bits & 1023) + (exponent ? 1024 : 0);
	for (let i = 1; i <= 15; i++) {
		const product = significand * i;
		if (exponent === 0 && product < 1024) {
			productTable[base + i] = product;
			continue;
		}
		const shift = Math.max(0, 21 - Math.clz32(product));
		let power = Math.max(1, exponent) + shift;
		let mantissa = product >> shift;
		const remainder = product - (mantissa << shift);
		const step = 1 << shift;
		if (2 * remainder > step || (2 * remainder === step && (mantissa & 1))) mantissa++;
		if (mantissa === 2048) {
			mantissa = 1024;
			power++;
		}
		productTable[base + i] = power >= 31 ? 0x7c00 : (power << 10) | (mantissa - 1024);
	}
}

function restore(payload: Uint8Array<ArrayBuffer>, length: number, stride: number) {
	if (stride === 0) return payload;
	const output = new Uint8Array(length);
	const dst = new Uint16Array(output.buffer);
	const groups = length / 64;
	for (let group = 0; group < groups; group++) {
		const pair = (group >>> 1) * 37;
		const side = group & 1;
		const offset = pair + 2 * side;
		const scale = payload[offset] | (payload[offset + 1] << 8);
		const base = scale << 4;
		if (!productTable[base + 1]) fillProducts(scale, base);
		const zero = (payload[pair + 4] >> (4 * side)) & 15;
		const start = pair + 5 + 16 * side;
		const row = Math.floor(group / stride);
		let write = row * stride * 32 + group % stride;
		for (let k = start; k < start + 16; k++) {
			const byte = payload[k];
			const a = (byte & 15) - zero;
			const b = (byte >>> 4) - zero;
			dst[write] = productTable[base + Math.abs(a)] | ((a >> 31) & 0x8000);
			write += stride;
			dst[write] = productTable[base + Math.abs(b)] | ((b >> 31) & 0x8000);
			write += stride;
		}
	}
	if (!littleEndian) {
		for (let i = 0; i < dst.length; i++) dst[i] = (dst[i] >>> 8) | (dst[i] << 8);
	}
	return output;
}

/** Bounded, backpressured decoder. Each block's restored bytes must pass its
 * SHA-256 check before they are handed to the consumer. Pipe to an atomic
 * file writer so a failed/truncated final block cannot become a cached model.
 */
export function decodeCodecPack(
	input: ReadableStream<Uint8Array>,
	expectedBytes: number,
	index?: { blocks: number; sha256: string }
) {
	if (!Number.isSafeInteger(expectedBytes) || expectedBytes <= 0) throw new Error('Invalid codec shard size.');
	if (index && (!Number.isSafeInteger(index.blocks) || index.blocks < 1 ||
		index.blocks > Math.min(65536, expectedBytes) || !/^[a-f0-9]{64}$/.test(index.sha256))) {
		throw new Error('Invalid Q4 header index.');
	}
	// A pinned hash of the ordered headers binds every verified block to its exact
	// shard and position. Only 15 kB of metadata is needed for the Haru codec.
	const headers = index ? new Uint8Array(40 * index.blocks) : undefined;
	let headerOffset = 0;
	const reader = input.getReader();
	let current: Uint8Array = new Uint8Array();
	let offset = 0;
	let written = 0;
	let cancelled = false;
	async function hasBytes() {
		while (offset === current.length) {
			const chunk = await reader.read();
			if (chunk.done) return false;
			current = chunk.value;
			offset = 0;
		}
		return true;
	}
	async function read(length: number) {
		const result = new Uint8Array(length);
		let copied = 0;
		while (copied < length) {
			if (!(await hasBytes())) throw new Error('Truncated Q4 codec shard.');
			const n = Math.min(length - copied, current.length - offset);
			result.set(current.subarray(offset, offset + n), copied);
			offset += n;
			copied += n;
		}
		return result;
	}
	return new ReadableStream<Uint8Array<ArrayBuffer>>({
		async pull(controller) {
			try {
				if (!written) {
					const magic = await read(4);
					if (String.fromCharCode(...magic) !== 'HQ41') throw new Error('Unsupported Q4 codec shard.');
				}
				const header = await read(40);
				if (headers) {
					if (headerOffset >= headers.length) throw new Error('Unexpected Q4 header count.');
					headers.set(header, headerOffset);
					headerOffset += header.length;
				}
				const view = new DataView(header.buffer);
				const size = view.getUint32(0, true);
				const stride = view.getUint32(4, true);
				if (!size || size > maxBlock || written + size > expectedBytes || (stride && size % (64 * stride))) {
					throw new Error('Invalid Q4 codec block size or layout.');
				}
				const data = await read(stride ? Math.ceil(size / 128) * 37 : size);
				const block = restore(data, size, stride);
				const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', block));
				if (digest.some((b, i) => b !== header[8 + i])) throw new Error('Damaged Q4 codec block.');
				written += size;
				if (written === expectedBytes && (await hasBytes())) throw new Error('Unexpected bytes after Q4 codec shard.');
				if (written === expectedBytes && headers && index) {
					if (headerOffset !== headers.length) throw new Error('Unexpected Q4 header count.');
					const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', headers));
					const hex = Array.from(hash, (byte) => byte.toString(16).padStart(2, '0')).join('');
					if (hex !== index.sha256) throw new Error('Wrong Q4 codec shard or block order.');
				}
				if (cancelled) return;
				controller.enqueue(block);
				if (written === expectedBytes) {
					controller.close();
					reader.releaseLock();
				}
			} catch (cause) {
				if (cancelled) return;
				controller.error(cause);
				try { await reader.cancel(cause); } finally { reader.releaseLock(); }
			}
		},
		async cancel(reason) {
			cancelled = true;
			try { await reader.cancel(reason); } finally { reader.releaseLock(); }
		}
	});
}
