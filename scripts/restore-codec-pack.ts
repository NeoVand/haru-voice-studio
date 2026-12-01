// Node 24+. Supply the normal model directory, a downloaded experimental transport
// directory, and a new output directory. The unchanged files remain linked to MODEL.
// node scripts/restore-codec-pack.ts MODEL PACK NEW_MODEL [--codec-only]
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, open, readFile, readdir, rm, stat, symlink } from 'node:fs/promises';
import { basename, join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { decodeCodecPack } from '../src/lib/haru/codec-pack.ts';

const [modelArg, packArg, outputArg, ...options] = process.argv.slice(2);
assert.ok(modelArg && packArg && outputArg && (!options.length || options.join(' ') === '--codec-only'),
	'Usage: node scripts/restore-codec-pack.ts MODEL PACK NEW_MODEL [--codec-only]');
const [model, pack, output] = [modelArg, packArg, outputArg].map((arg) => resolve(arg));
assert.ok(!output.startsWith(model + '/') && !output.startsWith(pack + '/'), 'Create the model outside its inputs.');
interface PackedShard {
	path: string;
	packed: string;
	wireBytes: number;
	decodedBytes: number;
	graphSha256: string;
	wireSha256: string;
	decodedSha256: string;
	headerIndex?: { blocks: number; sha256: string };
}
const manifest = JSON.parse(await readFile(join(pack, 'codec-pack.json'), 'utf8')) as {
	format: string;
	shards: PackedShard[];
};
assert.equal(manifest.format, 'haru-codec-q4-v1');
assert.ok(Array.isArray(manifest.shards));
const replaced = new Set<string>();
for (const s of manifest.shards) {
	assert.ok(/^onnx\/(encoder|decoder|head)\.onnx_data$/.test(s.path));
	assert.equal(s.packed, basename(s.path) + '.hcq4');
	assert.ok(!replaced.has(s.path), 'Duplicate shard.');
	replaced.add(s.path);
	for (const size of [s.wireBytes, s.decodedBytes]) assert.ok(Number.isSafeInteger(size) && size > 0);
	for (const digest of [s.graphSha256, s.wireSha256, s.decodedSha256]) assert.match(digest, /^[a-f0-9]{64}$/);
}
assert.ok(replaced.has('onnx/encoder.onnx_data') && replaced.has('onnx/decoder.onnx_data'));
if (options.length) replaced.delete('onnx/head.onnx_data');
await mkdir(output); // Exclusive: a retry can never overwrite an existing model.
try {
	await mkdir(join(output, 'onnx'));
	for (const dir of ['', 'onnx']) {
		for (const file of await readdir(join(model, dir))) {
			if (dir === '' && file === 'onnx') continue;
			const path = dir ? dir + '/' + file : file;
			if (!replaced.has(path)) await symlink(join(model, path), join(output, path));
		}
	}
	for (const s of manifest.shards) {
		if (!replaced.has(s.path)) continue;
		const graph = await readFile(join(model, s.path.slice(0, -5)));
		assert.equal(createHash('sha256').update(graph).digest('hex'), s.graphSha256, 'Wrong ONNX graph.');
		const packed = join(pack, s.packed);
		assert.equal((await stat(packed)).size, s.wireBytes, 'Wrong packed size.');
		const wireHash = createHash('sha256');
		const decodedHash = createHash('sha256');
		const input = Readable.toWeb(createReadStream(packed)) as ReadableStream<Uint8Array>;
		const checked = input.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
			transform(chunk, controller) {
				wireHash.update(chunk);
				controller.enqueue(chunk);
			}
		}));
		const file = await open(join(output, s.path), 'wx');
		try {
			const start = performance.now();
			for await (const block of decodeCodecPack(checked, s.decodedBytes, s.headerIndex)) {
				decodedHash.update(block);
				await file.writeFile(block);
			}
			assert.equal(wireHash.digest('hex'), s.wireSha256, 'Damaged packed shard.');
			assert.equal(decodedHash.digest('hex'), s.decodedSha256, 'Wrong restored shard.');
			console.log(s.path, s.wireBytes, '→', s.decodedBytes, 'bytes verified in',
				((performance.now() - start) / 1000).toFixed(2), 's');
		} finally {
			await file.close();
		}
	}
} catch (error) {
	await rm(output, { recursive: true, force: true });
	throw error;
}
