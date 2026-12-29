import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parse as parseYaml, stringify as stringifyYaml } from "yaml";
import { AGENT_DIR, IS_OMP } from "./host.ts";
import { addDefaultScheme, isProviderApi, routeFor, sameEndpoint, type MatchRow } from "./routing.ts";

export type ProviderApi = "openai-completions" | "openai-responses" | "anthropic-messages" | "google-generative-ai";
export type ProviderStyle = "openai" | "responses" | "anthropic" | "gemini" | "ollama";
export const REASONING_LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;
export type ReasoningLevel = (typeof REASONING_LEVELS)[number];
export type ReasoningSetting = {
	level: "off" | ReasoningLevel;
	addOnly?: boolean;
	// Undefined keeps each model's mapping. An empty string restores the default.
	value?: string;
};

type Thinking = {
	mode: string;
	efforts?: string[];
	levels?: string[];
	minLevel?: string;
	maxLevel?: string;
	defaultLevel?: string;
	effortMap?: Record<string, string>;
};

export type Model = {
	id: string;
	input?: string[];
	reasoning?: boolean;
	thinkingLevelMap?: Record<string, string | null>;
	thinking?: Thinking;
	contextWindow?: number;
	maxContextWindow?: number;
	maxTokens?: number;
	baseUrl?: string;
	headers?: Record<string, string>;
	auth?: string;
	authHeader?: boolean;
	api?: string;
};
export type Provider = {
	api?: string;
	baseUrl?: string;
	apiKey?: string;
	auth?: string;
	headers?: Record<string, string>;
	authHeader?: boolean;
	models?: (string | Model)[];
	compat?: Record<string, unknown>;
};
export type ModelsConfig = { providers: Record<string, Provider> };

// OMP prefers YAML and still accepts legacy JSON; normal Pi uses JSON only.
export const MODELS_PATH = (IS_OMP ? ["models.yml", "models.yaml", "models.json"] : ["models.json"])
	.map((name) => join(AGENT_DIR, name))
	.find(existsSync) ?? join(AGENT_DIR, IS_OMP ? "models.yml" : "models.json");
const IS_YAML_CONFIG = /\.ya?ml$/i.test(MODELS_PATH);

export const BUILTIN_PROVIDER_IDS = new Set([
	"anthropic",
	"openai",
	"azure-openai",
	"google",
	"vertex",
	"bedrock",
	"mistral",
	"groq",
	"cerebras",
	"xai",
	"openrouter",
	"vercel-ai-gateway",
	"zai",
	"huggingface",
	"kimi-for-coding",
	"minimax",
	"ollama",
]);

function ensureConfigDir() {
	mkdirSync(dirname(MODELS_PATH), { recursive: true });
}

export function loadModelsConfig(): ModelsConfig {
	ensureConfigDir();
	if (!existsSync(MODELS_PATH)) {
		return { providers: {} };
	}

	const raw = readFileSync(MODELS_PATH, "utf8").trim();
	if (!raw) return { providers: {} };

	const parsed = (IS_YAML_CONFIG ? parseYaml(raw) : JSON.parse(raw)) as ModelsConfig;
	if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
		throw new Error("models config must be an object");
	}
	parsed.providers ??= {};
	if (typeof parsed.providers !== "object" || Array.isArray(parsed.providers)) {
		throw new Error("providers must be an object");
	}
	for (const [id, provider] of Object.entries(parsed.providers)) {
		if (!provider || typeof provider !== "object" || Array.isArray(provider)) throw new Error(`Invalid provider "${id}".`);
		if (provider.models != null && !Array.isArray(provider.models)) throw new Error(`Expected a model list for "${id}".`);
	}
	return parsed;
}

export function saveModelsConfig(config: ModelsConfig) {
	ensureConfigDir();
	const content = IS_YAML_CONFIG ? stringifyYaml(config, { lineWidth: 0 }) : JSON.stringify(config, null, 2);
	writeFileSync(MODELS_PATH, `${content.trimEnd()}\n`, "utf8");
}

export function normalizeEndpoint(input: string, api: ProviderApi): string {
	return routeFor(input, api).baseUrl;
}

export function slugify(value: string): string {
	return value
		.toLowerCase()
		.replace(/[^a-z0-9]+/g, "-")
		.replace(/^-+|-+$/g, "")
		.replace(/--+/g, "-");
}

export function suggestProviderId(endpoint: string): string {
	const url = new URL(addDefaultScheme(endpoint));
	const host = url.hostname.replace(/^www\./, "").replace(/^api\./, "");
	const hostSlug = slugify(`${host}${url.port ? `-${url.port}` : ""}`) || "provider";
	return `custom-${hostSlug}`;
}

function normalizeStoredEndpoint(provider: Provider): string {
	const endpoint = typeof provider?.baseUrl === "string" ? provider.baseUrl.trim() : "";
	if (!endpoint) return "";
	const api = isProviderApi(provider.api) ? provider.api : "openai-completions";
	try {
		return normalizeEndpoint(endpoint, api);
	} catch {
		return endpoint.replace(/\/+$/, "");
	}
}

export function findProvidersByEndpoint(config: ModelsConfig, endpoint: string): string[] {
	return Object.entries(config.providers ?? {})
		.filter(([, provider]) => normalizeStoredEndpoint(provider) === endpoint)
		.map(([providerId]) => providerId)
		.sort((a, b) => a.localeCompare(b));
}

export function modelIdOf(model: Model | string): string {
	return typeof model === "string" ? model.trim() : typeof model?.id === "string" ? model.id.trim() : "";
}

export function asModel(model: Model | string): Model {
	return typeof model === "string" ? { id: model.trim() } : model;
}

export function modelsOf(provider: Provider) {
	return Array.isArray(provider.models) ? provider.models : [];
}

export function requireProvider(config: ModelsConfig, id: string): Provider {
	if (!Object.hasOwn(config.providers, id) || !config.providers[id]) throw new Error(`Provider "${id}" no longer exists.`);
	return config.providers[id];
}

export function unchangedProvider(config: ModelsConfig, id: string, snapshot: Provider): Provider {
	if (!Object.hasOwn(config.providers, id) || JSON.stringify(config.providers[id]) !== JSON.stringify(snapshot)) {
		throw new Error("Provider changed. Review the models again.");
	}
	return requireProvider(config, id);
}

export function applyMatch(model: Model, provider: Provider, row: MatchRow): Model {
	const route = row.chosen;
	const result = { ...model };
	if (!row.blocked) {
		const additions = Object.entries(row.profile.headers).filter(([name]) => !Object.hasOwn(row.savedHeaders, name));
		if (additions.length) result.headers = { ...model.headers, ...Object.fromEntries(additions) };
	}
	if (route.api === provider.api) delete result.api;
	else result.api = route.api;
	if (sameEndpoint(provider.baseUrl, route.baseUrl)) delete result.baseUrl;
	else result.baseUrl = route.baseUrl;
	return result;
}

export function matchedModel(provider: Provider, row: MatchRow): Model {
	const { model } = row;
	const result = applyMatch({ id: model.id, input: model.input ?? ["text"], reasoning: false }, provider, row);
	if (model.reasoning === true) applyReasoning(result, { level: "high" }, provider.api);
	return result;
}

export function newModel(id: string, api?: string): Model {
	const model: Model = { id, input: ["text", "image"] };
	applyReasoning(model, { level: "xhigh" }, api);
	return model;
}

export function buildProvider(style: ProviderStyle, api: ProviderApi, baseUrl: string, key: string, ids: string[]): Provider {
	const provider: Provider = {
		baseUrl,
		api,
		apiKey: key || (style === "ollama" ? "ollama" : "dummy"),
		models: ids.map((id) => newModel(id, api)),
	};
	if (IS_OMP && api === "anthropic-messages") provider.auth = "apiKey";
	if (style === "ollama") provider.compat = { supportsDeveloperRole: false, supportsReasoningEffort: false };
	return provider;
}

// OMP accepts both the current efforts list and older levels/range configs.
function configuredEfforts(thinking: Thinking): string[] {
	if (thinking.efforts) return thinking.efforts;
	if (thinking.levels) return thinking.levels;
	const levels: readonly string[] = REASONING_LEVELS;
	return levels.slice(levels.indexOf(thinking.minLevel ?? "minimal"), levels.indexOf(thinking.maxLevel ?? "high") + 1);
}

function optIn(level: ReasoningLevel) {
	return level === "xhigh" || level === "max";
}

export function enabledLevels(model: Model): ReasoningLevel[] {
	if (IS_OMP && model.thinking && model.reasoning !== false) {
		const efforts = configuredEfforts(model.thinking);
		return REASONING_LEVELS.filter((level) => efforts.includes(level));
	}
	// Older versions of better-custom wrote Pi mappings on both hosts.
	if (!model.reasoning) return [];
	return REASONING_LEVELS.filter((level) => {
		const mapped = model.thinkingLevelMap?.[level];
		return optIn(level) ? typeof mapped === "string" : mapped !== null;
	});
}

export function readModelOptions(model: Model) {
	const vision = Array.isArray(model.input) && model.input.includes("image");
	return { reasoning: enabledLevels(model).at(-1) ?? "off", vision };
}

export function providerValue(model: Model, level: ReasoningLevel) {
	return (IS_OMP ? model.thinking?.effortMap?.[level] : undefined) ?? model.thinkingLevelMap?.[level] ?? level;
}

export function applyReasoning(model: Model, { level, addOnly, value }: ReasoningSetting, api?: string) {
	if (level === "off") {
		model.reasoning = false;
		delete model.thinkingLevelMap;
		if (IS_OMP) delete model.thinking;
		return;
	}

	// Raising the ceiling fills in newly available levels. Adding one level
	// instead leaves gaps and higher levels alone, including on mixed selections.
	const previous = enabledLevels(model);
	const limit = REASONING_LEVELS.indexOf(level);
	const highest = previous.at(-1);
	const previousLimit = highest ? REASONING_LEVELS.indexOf(highest) : -1;
	const enabled = REASONING_LEVELS.filter((candidate, index) => {
		if (candidate === level) return true;
		if (addOnly) return previous.includes(candidate);
		return index < limit && (index > previousLimit || previous.includes(candidate));
	});
	model.reasoning = true;
	if (IS_OMP) {
		const thinking = { ...model.thinking };
		const efforts: string[] = [...enabled];
		if (model.thinking && configuredEfforts(model.thinking).includes("persistent")) efforts.push("persistent");
		if (thinking.defaultLevel && !efforts.includes(thinking.defaultLevel)) thinking.defaultLevel = level;
		const map = { ...thinking.effortMap };
		for (const candidate of enabled) {
			const legacy = model.thinkingLevelMap?.[candidate];
			if (typeof legacy === "string") map[candidate] ??= legacy;
		}
		if (value) map[level] = value;
		else if (value === "") delete map[level];
		if (Object.keys(map).length) thinking.effortMap = map;
		else delete thinking.effortMap;
		delete thinking.levels;
		delete thinking.minLevel;
		delete thinking.maxLevel;
		const mode = thinking.mode ?? ((model.api ?? api) === "anthropic-messages" ? "budget" : "effort");
		model.thinking = { ...thinking, mode, efforts };
		delete model.thinkingLevelMap;
		return;
	}

	// Pi requires an explicit string for xhigh and max. Other levels default
	// to enabled, so hiding one of those requires an explicit null.
	const map = { ...model.thinkingLevelMap };
	for (const candidate of REASONING_LEVELS) {
		if (!enabled.includes(candidate)) {
			if (!optIn(candidate)) map[candidate] = null;
			else if (map[candidate] != null) delete map[candidate];
		} else if (candidate === level && value !== undefined) {
			if (value || optIn(candidate)) map[candidate] = value || candidate;
			else delete map[candidate];
		} else if (optIn(candidate)) map[candidate] ??= candidate;
		else if (map[candidate] === null) delete map[candidate];
	}
	if (Object.keys(map).length) model.thinkingLevelMap = map;
	else delete model.thinkingLevelMap;
}
