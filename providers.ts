import {
	BUILTIN_PROVIDER_IDS, buildProvider, findProvidersByEndpoint, loadModelsConfig, modelIdOf, modelsOf,
	matchedModel, newModel, normalizeEndpoint, requireProvider, saveModelsConfig, slugify, suggestProviderId, unchangedProvider,
	type Provider, type ProviderApi, type ProviderStyle,
} from "./config.ts";
import { editText, inputKey, IS_OMP, type CommandContext } from "./host.ts";
import { reviewMatches } from "./match.ts";
import { editProfiles, profileLabel } from "./header-menu.ts";
import type { HeaderDraft, HeaderProfile } from "./headers.ts";
import { menu, pick, type Position } from "./picker.ts";
import { probeModels, type ProbeKey } from "./probe.ts";
import { INVALID_BASE, isProviderApi, type ListedModel, type Route } from "./routing.ts";

export function canProbe(provider: Provider) {
	return !!provider.baseUrl;
}

function probeRoute(provider: Provider): Route {
	return { api: isProviderApi(provider.api) ? provider.api : "openai-completions", baseUrl: provider.baseUrl ?? "" };
}

async function providerName(ctx: CommandContext, title: string, suggestion: string, draft: string, current?: string) {
	while (true) {
		const input = await editText(ctx, `${title} (blank: ${suggestion})`, draft);
		if (input === undefined) return null;
		draft = input.trim();
		if (current && !draft) return current;
		const id = slugify(draft || suggestion);
		if (id === current) return current;
		if (!id || Object.hasOwn(loadModelsConfig().providers, id)) {
			ctx.ui.notify(id ? `Provider "${id}" already exists. Choose another name.` : "Enter a provider name.", "warning");
			continue;
		}
		if (BUILTIN_PROVIDER_IDS.has(id) && !(await ctx.ui.confirm("Override built-in provider?", `Use your configuration instead of the built-in "${id}"?`))) continue;
		return id;
	}
}

export async function renameProvider(ctx: CommandContext, id: string) {
	const next = await providerName(ctx, `Rename ${id}`, id, "", id);
	if (!next || next === id) return id;
	const config = loadModelsConfig();
	requireProvider(config, id);
	if (Object.hasOwn(config.providers, next)) throw new Error(`Provider "${next}" already exists.`);
	// Keep its position in the file, including when the UI is sorted differently.
	config.providers = Object.fromEntries(Object.entries(config.providers).map(([name, value]) => [name === id ? next : name, value]));
	saveModelsConfig(config);
	ctx.ui.notify(`Renamed "${id}" to "${next}". Reselect its model in /model.`, "info");
	return next;
}

export async function deleteProvider(ctx: CommandContext, id: string) {
	const provider = requireProvider(loadModelsConfig(), id);
	const count = modelsOf(provider).length;
	const ok = await ctx.ui.confirm("Delete provider?", `Remove "${id}" and all ${count} of its models?\n${provider.baseUrl ?? ""}`);
	if (!ok) return false;
	const config = loadModelsConfig();
	if (JSON.stringify(requireProvider(config, id)) !== JSON.stringify(provider)) {
		throw new Error(`Provider "${id}" changed. Review it before deleting.`);
	}
	delete config.providers[id];
	saveModelsConfig(config);
	ctx.ui.notify(`Deleted provider "${id}".`, "info");
	return true;
}

type ModelDraft = { selected: Set<string>; position: Position; manual: string; headers: HeaderDraft };

function modelDraft(): ModelDraft {
	return { selected: new Set(), position: {}, manual: "", headers: { profiles: [] } };
}

async function manualModels(ctx: CommandContext, draft: ModelDraft, title: string) {
	while (true) {
		const text = await editText(ctx, `${title} · Model IDs (one per line or comma-separated)`, draft.manual);
		if (text === undefined) return null;
		draft.manual = text;
		const ids = [...new Set(text.split(/[,\r\n]/).map((id) => id.trim()).filter(Boolean))];
		if (ids.length) return ids;
		ctx.ui.notify("Enter at least one model ID.", "warning");
	}
}

type DiscoveryResult = { models: ListedModel[]; listBase?: string; profile?: HeaderProfile };

function manualResult(ids: string[]): DiscoveryResult {
	return { models: ids.map((id) => ({ id })) };
}

async function chooseModels(
	ctx: CommandContext, id: string, source: "manual" | "probe", draft: ModelDraft,
	provider: Provider, key: ProbeKey, existing: Set<string>,
): Promise<DiscoveryResult | null> {
	if (source === "manual") {
		const ids = await manualModels(ctx, draft, id);
		return ids ? manualResult(ids) : null;
	}
	while (true) {
		let discovery: DiscoveryResult;
		try {
			const probed = await probeModels(ctx, probeRoute(provider), key, draft.headers, provider);
			if (!probed) return null;
			if (!probed.models.length) throw new Error("The endpoint returned no models.");
			discovery = probed;
		} catch (error) {
			ctx.ui.notify(error instanceof Error ? error.message : "Model discovery failed.", "warning");
			const position: Position = {};
			while (true) {
				const action = await menu(ctx, `Discovery failed · ${id}`, [
					{ value: "retry", label: "Try again" },
					{ value: "headers", label: "Edit headers & retry" },
					{ value: "manual", label: "Add models manually" },
				], position);
				if (!action) return null;
				if (action === "retry") break;
				if (action === "headers") {
					const next = await editProfiles(ctx, draft.headers);
					if (!next) continue;
					draft.headers = next;
					break;
				}
				const manual = await manualModels(ctx, draft, id);
				if (manual) return manualResult(manual);
			}
			continue;
		}
		const available = new Map<string, ListedModel>();
		for (const model of discovery.models) if (!existing.has(model.id)) available.set(model.id, model);
		if (!available.size) {
			ctx.ui.notify("All discovered models are already configured.", "info");
			return null;
		}
		for (const value of draft.selected) if (!available.has(value)) draft.selected.delete(value);
		const rows = Array.from(available, ([value, model]) => ({
			value, label: value, detail: [model.name, model.owner].filter(Boolean).join(" · "),
		}));
		const picked = await pick(ctx, `New models · ${id}`, rows, {
			mode: "probe", position: draft.position, selected: draft.selected, confirm: "add",
		});
		if (!picked) return null;
		return {
			models: [...draft.selected].map((value) => available.get(value)!),
			listBase: discovery.listBase, profile: discovery.profile,
		};
	}
}

async function selectAddition(
	ctx: CommandContext, id: string, source: "manual" | "probe", draft: ModelDraft,
	provider: Provider, key: ProbeKey, ollama = provider.apiKey === "ollama",
) {
	const existing = new Set(modelsOf(provider).map(modelIdOf));
	while (true) {
		const result = await chooseModels(ctx, id, source, draft, provider, key, existing);
		if (!result) return null;
		const fresh = result.models.filter((model) => !existing.has(model.id));
		if (!fresh.length) {
			ctx.ui.notify("All selected models already exist.", "info");
			return null;
		}
		while (true) {
			const action = await menu(ctx, `Add ${fresh.length} models · ${id}`, [
				{ value: "quick", label: "Add with current defaults", detail: "Vision and reasoning up to xhigh · no test" },
				{ value: "review", label: "Review API matches", detail: "Choose an API and endpoint per model · testing optional" },
			]);
			if (action === "quick") {
				if (draft.headers.profiles.length && !(await ctx.ui.confirm("Discard draft headers?", "Quick add does not save metadata profiles."))) continue;
				return { ids: fresh.map((model) => model.id) };
			}
			if (action !== "review") break;
			const matches = await reviewMatches(ctx, provider, fresh, key, result.listBase, id, ollama, draft.headers, result.profile);
			if (matches) return { matches };
		}
	}
}

export async function addModels(ctx: CommandContext, id: string, source: "manual" | "probe") {
	const original = requireProvider(loadModelsConfig(), id);
	const result = await selectAddition(ctx, id, source, modelDraft(), original, { mode: "stored", value: original.apiKey });
	if (!result) return;
	const config = loadModelsConfig();
	const provider = result.matches ? unchangedProvider(config, id, original) : requireProvider(config, id);
	const models = modelsOf(provider);
	const existing = new Set(models.map(modelIdOf));
	const fresh = result.matches ? result.matches.map((row) => matchedModel(provider, row))
		: result.ids.filter((value) => !existing.has(value)).map((value) => newModel(value, provider.api));
	if (!fresh.length) {
		ctx.ui.notify("All selected models already exist.", "info");
		return;
	}
	config.providers[id] = { ...provider, models: models.concat(fresh) };
	saveModelsConfig(config);
	ctx.ui.notify(`Added ${fresh.length} models to "${id}". Reselect in /model.`, "info");
}

const STYLES = [
	{ value: "openai", api: "openai-completions", label: "OpenAI-compatible", detail: "Chat completions · discover models or enter IDs" },
	{ value: "responses", api: "openai-responses", label: "OpenAI Responses", detail: "Responses API" },
	{ value: "anthropic", api: "anthropic-messages", label: "Anthropic-compatible", detail: "Claude Messages API" },
	{ value: "gemini", api: "google-generative-ai", label: "Gemini native", detail: "Google Generative AI" },
	{ value: "ollama", api: "openai-completions", label: "Ollama-compatible", detail: "Local or remote Ollama · no API key required by default" },
] satisfies { value: ProviderStyle; api: ProviderApi; label: string; detail: string }[];

type Step = "style" | "endpoint" | "name" | "auth" | "key" | "models" | "manual" | "probe";

export async function addProvider(ctx: CommandContext): Promise<string | null> {
	let step: Step = "style";
	let style: ProviderStyle = "openai";
	let api: ProviderApi = "openai-completions";
	let raw = "";
	let endpoint = "";
	let id = "";
	let key = "";
	let auth: "literal" | "none" | undefined;
	const stylePosition: Position = {};
	const authPosition: Position = {};
	const method: Position = {};
	let draft = modelDraft();

	// Keep answers in this invocation only. Escape revisits the preceding step;
	// changing the destination must never forward an earlier key to a new URL.
	while (true) {
		if (step === "style") {
			const choice = await menu(ctx, "Add provider · 1/5 · Style", STYLES, stylePosition);
			if (!choice) return null;
			if (style !== choice) {
				key = "";
				auth = undefined;
				draft = modelDraft();
				Object.assign(authPosition, { query: "", focus: choice === "ollama" ? "none" : "literal" });
			}
			const selected = STYLES.find((item) => item.value === choice)!;
			style = selected.value;
			api = selected.api;
			step = "endpoint";
		} else if (step === "endpoint") {
			const example = style === "ollama" ? "http://localhost:11434/v1" : "https://api.example.com/v1";
			const input = await editText(ctx, `2/5 · Endpoint (e.g. ${example})`, raw);
			if (input === undefined) { step = "style"; continue; }
			raw = input.trim();
			let next: string;
			try {
				next = normalizeEndpoint(raw, api);
			} catch {
				ctx.ui.notify(INVALID_BASE, "warning");
				continue;
			}
			const same = findProvidersByEndpoint(loadModelsConfig(), next);
			if (same.length && !(await ctx.ui.confirm("Reuse endpoint?", `Already used by ${same.join(", ")}. Add another provider?`))) continue;
			if (next !== endpoint) {
				if (endpoint && id === suggestProviderId(endpoint)) id = "";
				key = "";
				auth = undefined;
				Object.assign(authPosition, { query: "", focus: style === "ollama" ? "none" : "literal" });
				draft = modelDraft();
				endpoint = next;
			}
			step = "name";
		} else if (step === "name") {
			const name = await providerName(ctx, "3/5 · Provider name", suggestProviderId(endpoint), id);
			if (!name) { step = "endpoint"; continue; }
			id = name;
			step = "auth";
		} else if (step === "auth") {
			const choice = await menu(ctx, `4/5 · API key · ${id}`, [
				{ value: "literal", label: "API key", detail: "Stored as plain text in the models config" },
				{ value: "none", label: "No API key", detail: `Save the placeholder "${style === "ollama" ? "ollama" : "dummy"}"` },
			], authPosition);
			if (!choice) { step = "name"; continue; }
			if (choice !== auth) { key = ""; draft = modelDraft(); }
			auth = choice === "literal" ? "literal" : "none";
			step = auth === "literal" ? "key" : "models";
		} else if (step === "key") {
			const title = key ? "API key (blank keeps your previous entry)" : "API key (saved as plain text)";
			const input = await inputKey(ctx, title);
			if (input === undefined) { step = "auth"; continue; }
			if (input.trim() && input.trim() !== key) draft = modelDraft();
			key = input.trim() || key;
			if (!key) { ctx.ui.notify("Enter a key or go back and select No API key.", "warning"); continue; }
			step = "models";
		} else if (step === "models") {
			const choice = await menu(ctx, `5/5 · Models · ${id}`, [
				{ value: "probe", label: "Discover from /models", detail: endpoint },
				{ value: "manual", label: "Add models manually", detail: "Type or paste a list of model IDs" },
				{ value: "headers", label: "Headers…", suffix: profileLabel(draft.headers) },
			], method);
			if (choice === "headers") {
				draft.headers = await editProfiles(ctx, draft.headers) ?? draft.headers;
				continue;
			}
			step = !choice ? auth === "literal" ? "key" : "auth" : choice === "manual" ? "manual" : "probe";
		} else {
			const token = auth === "literal" ? key : "";
			const provider = buildProvider(style, api, endpoint, token, []);
			const result = await selectAddition(ctx, id, step, draft, provider,
				{ mode: token ? "literal" : "none", value: token }, style === "ollama");
			if (!result) {
				step = "models";
				continue;
			}
			const config = loadModelsConfig();
			if (Object.hasOwn(config.providers, id)) {
				ctx.ui.notify(`Provider "${id}" already exists. Choose another name.`, "warning");
				step = "name";
				continue;
			}
			if (result.matches) {
				provider.models = result.matches.map((row) => matchedModel(provider, row));
				if (IS_OMP && result.matches.some((row) => row.chosen.api === "anthropic-messages")) provider.auth = "apiKey";
				config.providers[id] = provider;
			} else {
				config.providers[id] = buildProvider(style, api, endpoint, token, result.ids);
			}
			saveModelsConfig(config);
			ctx.ui.notify(`Saved ${modelsOf(config.providers[id]).length} models in "${id}". Open /model to use it.`, "info");
			return id;
		}
	}
}
