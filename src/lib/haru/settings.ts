import cards from './card-templates.json';

export type Language = keyof typeof cards.templates;
export const languages = cards.languages.map(({ code, label }) => ({ code: code as Language, label }));

export function defaultSettings() {
	return {
		language: 'en' as Language,
		name: 'Haru',
		persona: '',
		gender: '' as '' | 'female' | 'male',
		backchannel: 'mid' as '' | 'low' | 'mid' | 'high',
		otherName: '',
		relationship: '',
		situation: '',
		speakFirst: false,
		compactCodec: false,
		guidanceScale: 1.5,
		temperature: 0.7,
		topK: 25,
		topP: 1,
		eopBias: 0,
		seed: null as number | null,
		maxFrames: 27000,
		referenceSeconds: 180,
		dryEnabled: true,
		dryMultiplier: 0.8,
		dryBase: 1.75,
		dryAllowedLength: 1,
		dryLookback: 1024,
		dryMaxMatchLength: 32,
		dryMaxPenalty: 32
	};
}

export type HaruSettings = ReturnType<typeof defaultSettings>;

export function createCharacterCard(settings: HaruSettings): string {
	const template = cards.templates[settings.language];
	const fields = {
		persona: settings.persona,
		name: settings.name,
		gender: settings.gender && template.gender[settings.gender],
		backchannel: settings.backchannel && template.backchannel[settings.backchannel],
		other_name: settings.otherName,
		relationship: settings.relationship,
		situation: settings.situation
	};
	const lines = [template.lead];
	for (const field of Object.keys(fields) as (keyof typeof fields)[]) {
		const value = fields[field].trim();
		if (value) lines.push(template.headers[field], value);
	}
	return lines.join('\n');
}

export function normalizeSettings(input: unknown): HaruSettings {
	const result = defaultSettings();
	if (!input || typeof input !== 'object') return result;
	const data = input as Record<string, unknown>;

	if (typeof data.language === 'string' && Object.hasOwn(cards.templates, data.language)) {
		result.language = data.language as Language;
	}
	for (const field of ['name', 'persona', 'otherName', 'relationship', 'situation'] as const) {
		if (typeof data[field] === 'string') result[field] = data[field].slice(0, 5000);
	}
	if (data.gender === 'female' || data.gender === 'male') result.gender = data.gender;
	if (data.backchannel === '' || data.backchannel === 'low' || data.backchannel === 'mid' || data.backchannel === 'high') {
		result.backchannel = data.backchannel;
	}
	for (const field of ['dryEnabled', 'speakFirst', 'compactCodec'] as const) {
		if (typeof data[field] === 'boolean') result[field] = data[field];
	}

	const bounded = (key: keyof HaruSettings, min: number, max: number, whole = false) => {
		const value = data[key];
		if (typeof value !== 'number' || !Number.isFinite(value)) return Number(result[key]);
		return Math.min(max, Math.max(min, whole ? Math.trunc(value) : value));
	};
	result.guidanceScale = bounded('guidanceScale', 1, 2);
	result.temperature = bounded('temperature', 0, 10);
	result.topK = bounded('topK', 0, 248320, true);
	result.topP = bounded('topP', 0, 1);
	result.eopBias = bounded('eopBias', -100, 100);
	result.maxFrames = bounded('maxFrames', 1, 27000, true);
	result.referenceSeconds = bounded('referenceSeconds', 3, 180);
	result.dryMultiplier = bounded('dryMultiplier', 0, 100);
	result.dryBase = bounded('dryBase', 1, 100);
	result.dryAllowedLength = bounded('dryAllowedLength', 1, 1024, true);
	result.dryLookback = bounded('dryLookback', 1, 27000, true);
	result.dryMaxMatchLength = bounded('dryMaxMatchLength', 1, 1024, true);
	result.dryMaxPenalty = bounded('dryMaxPenalty', 0, 1000);
	if (typeof data.seed === 'number' && Number.isFinite(data.seed)) result.seed = data.seed >>> 0;
	return result;
}
