import { createHash } from 'node:crypto';
import { gzipSync } from 'node:zlib';
import { expect, it } from 'vitest';
import { restorePackedModel } from './packed-model';

const blocks = [Uint8Array.of(11, 22, 33, 44, 55), Uint8Array.of(66, 77, 88)];
const chunks = blocks.map((block) => createHash('sha256').update(block).digest('base64'));
const bytes = Uint8Array.from(blocks.flatMap((block) => [...block]));
const packed = (data: Uint8Array) => new Response(gzipSync(data)).body!;

it.each(['plain', 'planes'])('verifies and recovers %s blocks, including an odd tail', async (layout) => {
	const data = layout === 'planes' ? Uint8Array.of(11, 33, 55, 22, 44, 66, 88, 77) : bytes;
	const stream = restorePackedModel(packed(data), { decodedBytes: 8, layout, chunks }, 5);
	expect(new Uint8Array(await new Response(stream).arrayBuffer())).toEqual(bytes);
});

it.each([
	{ data: bytes.subarray(0, 6), issue: 'Incomplete' },
	{ data: Uint8Array.from([...bytes, 0]), issue: 'exceeds' },
	{ data: new Uint8Array(8), issue: 'SHA-256' }
])('rejects a payload with a $issue error', async ({ data, issue }) => {
	const stream = restorePackedModel(packed(data), { decodedBytes: 8, layout: 'plain', chunks }, 5);
	await expect(new Response(stream).arrayBuffer()).rejects.toThrow(issue);
});
