import {
	AutoTokenizer,
	env,
	PretrainedConfig,
	PreTrainedModel,
	Tensor,
	type PreTrainedTokenizer
} from '@huggingface/transformers';
import runtimeModule from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url';
import runtimeBinary from 'onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url';
import type { EngineReply, EngineRequest, HaruFrame } from './engine';
import { createCharacterCard, type HaruSettings } from './settings';
import { EOP, EOS, PAD, Sampler } from './sampling';
import { hostedModelFetch } from './model-files';
import { hiddenGroups, rms } from './trace';
import { EncoderSilence, knownEncoder } from './encoder-silence';

const MODEL = 'haru-4b';
const DIM = 64;
type Feeds = Record<string, Tensor>;
type Name = 'embed' | 'backbone' | 'encoder' | 'head' | 'decoder';
type Graphs = Record<Name, PreTrainedModel>;
interface AudioDescription {
	encoder: number[][];
	decoder: number[][];
	latentStd: number;
	silence: number[];
	shards: Record<'encoder' | 'decoder' | 'head', number>;
}

function report(message: string, fraction: number | null = null) {
	self.postMessage({ kind: 'progress', message, fraction } satisfies EngineReply);
}

async function metadata<T>(url: string): Promise<T> {
	const response = (await env.fetch(url)) as Response;
	if (!response.ok || response.headers.get('content-type')?.includes('text/html')) {
		throw new Error(
			'Haru’s local model files are missing. Prepare the model as described in the project README, then reconnect.'
		);
	}
	return response.json() as Promise<T>;
}

const float = (array: Float32Array, dims: number[]) => new Tensor('float32', array, dims);
const int = (values: number[], dims: number[]) =>
	new Tensor('int64', BigInt64Array.from(values, BigInt), dims);
// Codec history remains FP16. The language backbone requires FP32 residuals
// and recurrent states because some Haru activations exceed the FP16 range.
const zeros = (dims: number[]) =>
	new Tensor('float16', new Uint16Array(dims.reduce((n, d) => n * d, 1)), dims);

function emptyState(shapes: number[][]): Feeds {
	return Object.fromEntries(shapes.map((dims, i) => ['state_' + i, zeros(dims)]));
}

function cacheName(k: string) {
	return k.startsWith('present.')
		? k.replace('present.', 'past_key_values.')
		: k.replace('present_', 'past_');
}

function emptyBackbone() {
	const zeroCache = (dims: number[]) => float(new Float32Array(dims.reduce((n, d) => n * d, 1)), dims);
	const feeds: Feeds = {};
	for (let i = 0; i < 32; i++) {
		if (i % 4 === 3) {
			feeds['past_key_values.' + i + '.key'] = zeroCache([1, 4, 0, 256]);
			feeds['past_key_values.' + i + '.value'] = zeroCache([1, 4, 0, 256]);
		} else {
			feeds['past_conv.' + i] = zeroCache([1, 8192, 3]);
			feeds['past_recurrent.' + i] = zeroCache([1, 32, 128, 128]);
		}
	}
	return feeds;
}

function cacheLocations(name: Name, audio: AudioDescription): Record<string, 'gpu-buffer'> {
	const locations: Record<string, 'gpu-buffer'> = {};
	// These intermediate values go directly to the next graph on the same device.
	if (name === 'embed') locations.inputs_embeds = 'gpu-buffer';
	if (name === 'backbone') {
		locations.hidden = 'gpu-buffer';
		for (let i = 0; i < 32; i++) {
			const outputs =
				i % 4 === 3
					? ['present.' + i + '.key', 'present.' + i + '.value']
					: ['present_conv.' + i, 'present_recurrent.' + i];
			for (const k of outputs) locations[k] = 'gpu-buffer';
		}
	}
	if (name === 'encoder' || name === 'decoder')
		audio[name].forEach((_, i) => (locations['next_' + i] = 'gpu-buffer'));
	return locations;
}

class Conversation {
	private enc: Feeds;
	private dec: Feeds;
	private backbone = emptyBackbone();
	private position = 0;
	private emitted = 0;
	private previousToken = PAD;
	private previousAudio = new Float32Array(DIM);
	private sampler: Sampler;
	private pendingIds: number[] = [];
	private gap = false;

	constructor(
		private models: Graphs,
		private tokenizer: PreTrainedTokenizer,
		private audio: AudioDescription,
		private settings: HaruSettings,
		private silence: EncoderSilence | null
	) {
		this.sampler = new Sampler(settings);
		this.enc = emptyState(audio.encoder);
		this.dec = emptyState(audio.decoder);
	}

	dispose() {
		for (const state of [this.enc, this.dec, this.backbone]) {
			for (const tensor of Object.values(state)) tensor.dispose();
		}
	}

	private async codec(which: 'encoder' | 'decoder', data: Float32Array) {
		const state = which === 'encoder' ? this.enc : this.dec;
		const feeds = {
			...state,
			[which === 'encoder' ? 'audio' : 'latent']: float(data, [1, data.length])
		};
		const outputs: Feeds = (await this.models[which](feeds)) as Feeds;
		for (const [key, value] of Object.entries(state)) {
			value.dispose();
			state[key] = outputs[key.replace('state_', 'next_')];
		}
		return outputs[which === 'encoder' ? 'mean' : 'audio'].data as Float32Array<ArrayBuffer>;
	}

	private async encode(data: Float32Array, noiseScale: number) {
		const run = () => this.codec('encoder', data);
		const mean = await (this.silence ? this.silence.encode(data, run) : run());
		return mean.map((x) => x + noiseScale * this.sampler.normal());
	}

	private async forward(ids: number[], model: Float32Array[], user: Float32Array[], advance = true) {
		const n = ids.length;
		const stream = (latents: Float32Array[]) => {
			const data = new Float32Array(n * DIM);
			const mask = new Float32Array(n);
			latents.forEach((value, i) => {
				if (value.length) {
					data.set(value, i * DIM);
					mask[i] = 1;
				}
			});
			return [float(data, [1, n, DIM]), float(mask, [1, n, 1])] as const;
		};
		const [m, mMask] = stream(model),
			[u, uMask] = stream(user);
		const embed: Feeds = (await this.models.embed({
			input_ids: int(ids, [1, n]),
			model: m,
			model_mask: mMask,
			user: u,
			user_mask: uMask
		})) as Feeds;
		const positions = Array.from({ length: n }, (_, i) => this.position + i);
		const result: Feeds = (await this.models.backbone({
			...this.backbone,
			...embed,
			position_ids: int([...positions, ...positions, ...positions], [3, 1, n]),
			attention_mask: new Tensor('int64', new BigInt64Array(this.position + n).fill(1n), [
				1,
				this.position + n
			])
		})) as Feeds;
		embed.inputs_embeds.dispose();
		if (advance) {
			for (const [k, v] of Object.entries(result)) {
				if (!k.startsWith('present')) continue;
				const key = cacheName(k);
				this.backbone[key].dispose();
				this.backbone[key] = v;
			}
			this.position += n;
		}
		return result;
	}

	async start(reference?: Float32Array) {
		const card = createCharacterCard(this.settings);
		const ids = card
			? this.tokenizer.encode('<|im_start|>system\n' + card + '<|im_end|>\n', {
					add_special_tokens: false
				})
			: [];
		const empty = new Float32Array(0);
		const model = Array<Float32Array>(ids.length).fill(empty);
		const user = Array<Float32Array>(ids.length).fill(empty);
		let room = Float32Array.from(this.audio.silence);
		let quietest = Infinity;
		if (reference?.length) {
			const frames = Math.ceil(reference.length / 3200);
			const noise = (this.sampler.normal() * this.audio.latentStd) / 0.8;
			for (let i = 0; i < frames; i++) {
				report('Preparing voice reference', i / frames);
				const chunk = reference.subarray(i * 3200, (i + 1) * 3200);
				const input = new Float32Array(3200);
				input.set(chunk);
				const latent = await this.encode(input, noise);
				const energy = input.reduce((a, x) => a + x * x, 0);
				if (chunk.length === 3200 && energy < quietest) {
					room = latent;
					quietest = energy;
				}
				ids.push(i === frames - 1 ? EOP : PAD);
				model.push(latent);
				user.push(empty);
			}
			// Reference conditioning and live microphone input have separate codec histories.
			Object.values(this.enc).forEach((v) => v.dispose());
			this.enc = emptyState(this.audio.encoder);
			this.silence?.reset();
		}
		const grid = this.settings.speakFirst ? [PAD, EOP] : ids.length ? [] : [PAD];
		for (const token of grid) {
			ids.push(token);
			model.push(room);
			user.push(Float32Array.from(this.audio.silence));
		}
		let output: Feeds | undefined;
		for (let i = 0; i < ids.length; i += 64) {
			report('Preparing conversation', i / ids.length);
			output?.hidden.dispose();
			output = await this.forward(ids.slice(i, i + 64), model.slice(i, i + 64), user.slice(i, i + 64));
		}
		if (!output) throw new Error('The conversation prompt is empty.');
		const frame = await this.emit(output);
		if (!frame.done) {
			report('Warming up live audio');
			if (!reference?.length) {
				await this.codec('encoder', new Float32Array(3200));
				Object.values(this.enc).forEach((v) => v.dispose());
				this.enc = emptyState(this.audio.encoder);
			}
			// Compile the one-token decode shape without advancing the real conversation
			// or consuming random samples. The live conversation still starts at frame 1.
			const warm = await this.forward([this.previousToken], [this.previousAudio], [room], false);
			Object.values(warm).forEach((tensor) => tensor.dispose());
		}
		return frame;
	}

	async step(pcm: Float32Array) {
		const started = performance.now();
		const user = await this.encode(pcm, (this.sampler.normal() * this.audio.latentStd) / 0.8);
		const frame = await this.emit(await this.forward([this.previousToken], [this.previousAudio], [user]));
		frame.trace.inputLatent = Array.from(user);
		frame.trace.inputRms = rms(pcm);
		frame.trace.stepMs = performance.now() - started;
		return frame;
	}

	private async emit(output: Feeds): Promise<HaruFrame> {
		const id = this.sampler.token(
			output.logits.data as Float32Array,
			output.stream_logits.data as Float32Array,
			this.emitted === 0 && this.settings.speakFirst
		);
		const noise = Float32Array.from({ length: DIM }, () => this.sampler.normal());
		const head: Feeds = (await this.models.head({
			hidden: output.hidden,
			noise: float(noise, [1, DIM]),
			guidance: float(Float32Array.of(this.settings.guidanceScale), [1])
		})) as Feeds;
		// Only the final hidden vector is observed. Attention and recurrent caches stay on the GPU.
		const hidden = this.emitted % 3 === 0
			? hiddenGroups((await output.hidden.ort_tensor.getData()) as Float32Array)
			: null;
		output.hidden.dispose();
		this.previousAudio = head.latent.data as Float32Array<ArrayBuffer>;
		this.previousToken = id;
		const audio = await this.codec('decoder', this.previousAudio);
		let text = '';
		if (id === PAD || id === EOP) {
			if (!this.gap) text = ' ';
			this.gap = true;
		} else {
			this.gap = false;
			this.pendingIds.push(id);
			const decoded = this.tokenizer.decode(this.pendingIds, { skip_special_tokens: false });
			if (!decoded.endsWith('\uFFFD')) {
				text = decoded;
				this.pendingIds = [];
			}
		}
		this.emitted++;
		for (let i = 0; i < audio.length; i++) audio[i] = Math.max(-1, Math.min(1, audio[i]));
		if (!audio.every(Number.isFinite))
			throw new Error('The GPU returned invalid audio. Reconnect to restart the model.');
		const token = id === PAD ? 'PAD' : id === EOP ? 'EOP' : id === EOS ? 'EOS'
			: this.tokenizer.decode([id], { skip_special_tokens: false });
		return {
			audio, text, done: this.emitted >= this.settings.maxFrames,
			trace: {
				frame: this.emitted, inputLatent: null, outputLatent: Array.from(this.previousAudio),
				hidden, inputRms: null, outputRms: rms(audio), stepMs: null, tokenId: id, token
			}
		};
	}
}

async function load(root: string, compactCodec: boolean) {
	report('Checking WebGPU');
	const gpu = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
	if (!gpu)
		throw new Error('A WebGPU adapter is unavailable. Enable hardware acceleration and reopen Haru.');
	if (!gpu.features.has('shader-f16'))
		throw new Error('This GPU lacks the 16-bit floating-point support Haru requires.');
	env.allowLocalModels = true;
	env.allowRemoteModels = false;
	env.useBrowserCache = false;
	env.useWasmCache = false;
	env.localModelPath = root;
	const source = import.meta.env.VITE_HARU_MODEL_BASE_URL as string | undefined;
	if (source) env.fetch = await hostedModelFetch(root + MODEL + '/', source, report, undefined, compactCodec);
	const wasm = env.backends.onnx.wasm;
	if (wasm) {
		wasm.numThreads = 1;
		wasm.wasmPaths = {
			mjs: new URL(runtimeModule, self.location.origin).href,
			wasm: new URL(runtimeBinary, self.location.origin).href
		};
	}
	const dir = root + MODEL + '/onnx/';
	// Verify the topology from the loader's existing response. A failed or unfamiliar
	// fingerprint only disables the silence shortcut.
	const modelFetch = env.fetch;
	const encoderPath = new URL(dir + 'encoder.onnx', self.location.origin).pathname;
	let encoderMatches = Promise.resolve(false);
	env.fetch = async (url, options) => {
		const response = await modelFetch(url, options) as Response;
		if (response.ok && new URL(url, self.location.origin).pathname === encoderPath) {
			encoderMatches = (async () => knownEncoder(await response.clone().arrayBuffer()))().catch(() => false);
		}
		return response;
	};
	const audio = await metadata<AudioDescription>(dir + 'audio.json');
	const shards = {
		...audio.shards,
		...(await metadata<Record<'backbone' | 'embed', number>>(dir + 'backbone.json'))
	};
	const tokenizer = await AutoTokenizer.from_pretrained(MODEL, { local_files_only: true });
	const models = {} as Graphs;
	const names: Name[] = ['backbone', 'embed', 'encoder', 'head', 'decoder'];
	const labels = [
		'language model',
		'input embeddings',
		'microphone encoder',
		'voice model',
		'audio decoder'
	];
	for (const [index, name] of names.entries()) {
		const status = 'Loading ' + labels[index];
		const progressByShard = new Map<string, number>();
		let lastPosted = 0;
		report(status, index / names.length);
		try {
			models[name] = await PreTrainedModel.from_pretrained(MODEL, {
				config: new PretrainedConfig({ model_type: 'haru', architectures: ['PreTrainedModel'] }),
				local_files_only: true,
				device: 'webgpu',
				dtype: 'fp32',
				model_file_name: name,
				use_external_data_format: shards[name],
				session_options: { preferredOutputLocation: cacheLocations(name, audio) },
				progress_callback: (event) => {
					if (event.status !== 'progress' || !event.file.includes('.onnx_data')) return;
					progressByShard.set(event.file, event.progress / 100);
					const now = performance.now();
					if (now - lastPosted < 120) return;
					lastPosted = now;
					const sum = Array.from(progressByShard.values()).reduce((a, b) => a + b, 0);
					report(status, (index + Math.min(1, sum / shards[name])) / names.length);
				}
			});
		} catch (err) {
			throw new Error(
				'Could not load Haru’s ' +
					labels[index] +
					'. ' +
					(err instanceof Error ? err.message : String(err)),
				{ cause: err }
			);
		}
	}
	return { models, tokenizer, audio, supportsSilence: await encoderMatches };
}

let loaded: Awaited<ReturnType<typeof load>> | null = null;
let conversation: Conversation | null = null;
self.onmessage = async ({ data }: MessageEvent<EngineRequest>) => {
	try {
		if (data.kind === 'reset') {
			conversation?.dispose();
			conversation = null;
			return;
		}
		let frame: HaruFrame;
		if (data.kind === 'start') {
			if (conversation) throw new Error('This conversation has already started.');
			loaded ??= await load(data.modelRoot, data.settings.compactCodec);
			const { models, tokenizer, audio, supportsSilence } = loaded;
			conversation = new Conversation(models, tokenizer, audio, data.settings, supportsSilence ? new EncoderSilence() : null);
			frame = await conversation.start(data.reference);
		} else {
			if (!conversation) throw new Error('Start the conversation before sending audio.');
			frame = await conversation.step(data.pcm);
		}
		self.postMessage({ kind: 'frame', frame } satisfies EngineReply, { transfer: [frame.audio.buffer] });
	} catch (err) {
		self.postMessage({
			kind: 'error',
			message: err instanceof Error ? err.message : String(err)
		} satisfies EngineReply);
	}
};
