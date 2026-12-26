import {
	BUILTIN_PROVIDER_IDS, buildProvider, findProvidersByEndpoint, loadModelsConfig, modelIdOf, modelsOf,
	newModel, normalizeEndpoint, requireProvider, saveModelsConfig, slugify, suggestProviderId,
	type Provider, type ProviderApi, type ProviderStyle,
} from "./config.ts";
import { editText, inputKey, type CommandContext } from "./host.ts";
import { menu, pick, type Position } from "./picker.ts";
import { probeModels } from "./probe.ts";

export function canProbe(provider: Provider) {
	return provider.api !== "anthropic-messages" && !!provider.baseUrl;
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

type ModelDraft = { selected: Set<string>; position: Position; manual: string };

function modelDraft(): ModelDraft {
	return { selected: new Set(), position: {}, manual: "" };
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

async function chooseModels(
	ctx: CommandContext, id: string, source: "manual" | "probe", draft: ModelDraft,
	baseUrl: string, key: Parameters<typeof probeModels>[2], existing = new Set<string>(),
) {
	if (source === "manual") return manualModels(ctx, draft, id);
	while (true) {
		let ids: string[] | null;
		try {
			ids = await probeModels(ctx, baseUrl, key);
			if (!ids) return null;
			if (!ids.length) throw new Error("The endpoint returned no models.");
		} catch (error) {
			ctx.ui.notify(error instanceof Error ? error.message : "Model discovery failed.", "warning");
			const position: Position = {};
			while (true) {
				const action = await menu(ctx, `Discovery failed · ${id}`, [
					{ value: "retry", label: "Try again" },
					{ value: "manual", label: "Add models manually" },
				], position);
				if (!action) return null;
				if (action === "retry") break;
				const manual = await manualModels(ctx, draft, id);
				if (manual) return manual;
			}
			continue;
		}
		const available = new Set(ids.filter((model) => !existing.has(model)));
		if (!available.size) {
			ctx.ui.notify("All discovered models are already configured.", "info");
			return null;
		}
		for (const value of draft.selected) if (!available.has(value)) draft.selected.delete(value);
		const rows = Array.from(available, (value) => ({ value, label: value }));
		const picked = await pick(ctx, `New models · ${id}`, rows, {
			mode: "probe", position: draft.position, selected: draft.selected, confirm: "add",
		});
		return picked ? [...draft.selected] : null;
	}
}

export async function addModels(ctx: CommandContext, id: string, source: "manual" | "probe") {
	const original = requireProvider(loadModelsConfig(), id);
	const ids = await chooseModels(ctx, id, source, modelDraft(), original.baseUrl ?? "",
		{ mode: "stored", value: original.apiKey }, new Set(modelsOf(original).map(modelIdOf)));
	if (!ids?.length) return;
	const config = loadModelsConfig();
	const provider = requireProvider(config, id);
	const models = modelsOf(provider);
	const existing = new Set(models.map(modelIdOf));
	const fresh = ids.filter((value) => !existing.has(value));
	if (!fresh.length) {
		ctx.ui.notify("All selected models already exist.", "info");
		return;
	}
	config.providers[id] = { ...provider, models: models.concat(fresh.map((value) => newModel(value, provider.api))) };
	saveModelsConfig(config);
	ctx.ui.notify(`Added ${fresh.length} model${fresh.length === 1 ? "" : "s"} to "${id}".`, "info");
}

const STYLES = [
	{ value: "openai", label: "OpenAI-compatible", detail: "Chat completions · discover models or enter IDs" },
	{ value: "anthropic", label: "Anthropic-compatible", detail: "Messages API · enter model IDs" },
	{ value: "ollama", label: "Ollama-compatible", detail: "Local or remote Ollama · no API key required by default" },
];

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
			style = choice as ProviderStyle;
			api = style === "anthropic" ? "anthropic-messages" : "openai-completions";
			step = "endpoint";
		} else if (step === "endpoint") {
			const example = style === "ollama" ? "http://localhost:11434/v1" : "https://api.example.com/v1";
			const input = await editText(ctx, `2/5 · Endpoint (e.g. ${example})`, raw);
			if (input === undefined) { step = "style"; continue; }
			raw = input.trim();
			let next: string;
			try {
				if (!raw || /\s/.test(raw)) throw new Error();
				next = normalizeEndpoint(raw, api);
				if (!/^https?:\/\//.test(next)) throw new Error();
			} catch {
				ctx.ui.notify("Enter a valid HTTP or HTTPS endpoint.", "warning");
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
			auth = choice === "literal" ? "literal" : "none";
			step = auth === "literal" ? "key" : api === "anthropic-messages" ? "manual" : "models";
		} else if (step === "key") {
			const title = key ? "API key (blank keeps your previous entry)" : "API key (saved as plain text)";
			const input = await inputKey(ctx, title);
			if (input === undefined) { step = "auth"; continue; }
			key = input.trim() || key;
			if (!key) { ctx.ui.notify("Enter a key or go back and select No API key.", "warning"); continue; }
			step = api === "anthropic-messages" ? "manual" : "models";
		} else if (step === "models") {
			const choice = await menu(ctx, `5/5 · Models · ${id}`, [
				{ value: "probe", label: "Discover from /models", detail: endpoint },
				{ value: "manual", label: "Add models manually", detail: "Type or paste a list of model IDs" },
			], method);
			step = !choice ? auth === "literal" ? "key" : "auth" : choice === "manual" ? "manual" : "probe";
		} else {
			const token = auth === "literal" ? key : "";
			const ids = await chooseModels(ctx, id, step, draft, endpoint, { mode: token ? "literal" : "none", value: token });
			if (!ids?.length) {
				step = api !== "anthropic-messages" ? "models" : auth === "literal" ? "key" : "auth";
				continue;
			}
			const config = loadModelsConfig();
			if (Object.hasOwn(config.providers, id)) {
				ctx.ui.notify(`Provider "${id}" already exists. Choose another name.`, "warning");
				step = "name";
				continue;
			}
			config.providers[id] = buildProvider(style, api, endpoint, token, ids);
			saveModelsConfig(config);
			ctx.ui.notify(`Saved "${id}". Open /model to use it.`, "info");
			return id;
		}
	}
}
