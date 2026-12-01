// This research worker is never imported by the application.
import { PreTrainedModel, type Tensor } from '@huggingface/transformers';
import '../src/lib/haru/worker';
import { PAD, EOP } from '../src/lib/haru/sampling';

type Feeds = Record<string, Tensor>;
export interface TeacherInput { token: number; assistant: number[] | null; microphone: number[] | null }
export interface TeacherSoft { ids: number[]; probabilities: number[]; tailMass: number }
export interface TeacherStep {
	context: TeacherInput[];
	soft: TeacherSoft;
	noise: number[];
	guidance: number;
}

function distribution(scores: Float32Array, stream: Float32Array): TeacherSoft {
	const k = 32;
	const top: number[] = [];
	const value = (id: number) => id === PAD ? stream[0] : id === EOP ? stream[1] : scores[id];
	for (let id = 0; id < scores.length; id++) {
		const x = value(id);
		if (!Number.isFinite(x)) throw new Error('Non-finite teacher logit.');
		if (top.length === k && x <= value(top[k - 1])) continue;
		let j = top.length;
		while (j && x > value(top[j - 1])) j--;
		top.splice(j, 0, id);
		if (top.length > k) top.pop();
	}
	const max = value(top[0]);
	let normalizer = 0;
	for (let id = 0; id < scores.length; id++) normalizer += Math.exp(value(id) - max);
	const probabilities = top.map((id) => Math.exp(value(id) - max) / normalizer);
	return { ids: top, probabilities, tailMass: Math.max(0, 1 - probabilities.reduce((a, b) => a + b, 0)) };
}

// Call the original method with its owning model below.
// eslint-disable-next-line @typescript-eslint/unbound-method
const forward: (this: PreTrainedModel, feeds: Feeds) => Promise<Feeds> = PreTrainedModel.prototype.forward;
let context: TeacherInput[] = [];
let emitted = 0;
let soft: TeacherSoft | undefined;
PreTrainedModel.prototype.forward = async function (this: PreTrainedModel, feeds: Feeds) {
	const outputs = await forward.call(this, feeds);
	if (feeds.input_ids && feeds.model_mask && feeds.user_mask) {
		const ids = feeds.input_ids.data as BigInt64Array;
		const stream = (name: 'model' | 'user', i: number) => Number(feeds[name + '_mask'].data[i])
			? Array.from((feeds[name].data as Float32Array).subarray(64 * i, 64 * (i + 1))) : null;
		const rows = Array.from(ids, (id, i) => ({
			token: Number(id), assistant: stream('model', i), microphone: stream('user', i)
		}));
		// Prefill may have several chunks. Each subsequent real step has one row.
		// The one-token warmup between the first two real frames is replaced here.
		context = emitted ? rows : context.concat(rows);
	}
	if (outputs.logits && outputs.stream_logits) {
		soft = distribution(outputs.logits.data as Float32Array, outputs.stream_logits.data as Float32Array);
	}
	if (feeds.noise && feeds.guidance && outputs.latent) {
		if (!context.length || !soft) throw new Error('Speech and token teacher outputs are misaligned.');
		const step: TeacherStep = { context, soft, noise: Array.from(feeds.noise.data as Float32Array),
			guidance: Number(feeds.guidance.data[0]) };
		self.postMessage({ kind: 'teacher', step });
		context = [];
		soft = undefined;
		emitted++;
	}
	return outputs;
};
