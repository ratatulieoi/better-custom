import {
	applyMatch, applyReasoning, asModel, enabledLevels, loadModelsConfig, modelIdOf, modelsOf, providerValue, readModelOptions,
	REASONING_LEVELS, requireProvider, saveModelsConfig, unchangedProvider, type Model, type Provider, type ReasoningLevel,
	type ReasoningSetting,
} from "./config.ts";
import { editText, IS_OMP, supportsMaxReasoning, type CommandContext } from "./host.ts";
import { reviewMatches } from "./match.ts";
import { menu, type Item, type Position } from "./picker.ts";

type Change = { description: string; apply(model: Model, api?: string): void };

export function modelItems(provider: Provider): Item[] {
	const items: Item[] = [];
	for (const entry of modelsOf(provider)) {
		const id = modelIdOf(entry);
		if (!id) continue;
		const model = asModel(entry);
		const options = readModelOptions(model);
		const details = [model.api ?? provider.api ?? "custom"];
		if (options.reasoning !== "off") details.push(`reasoning:${options.reasoning}`);
		if (options.vision) details.push("vision");
		if (model.contextWindow) details.push(`context ${model.contextWindow}`);
		if (model.maxTokens) details.push(`max ${model.maxTokens}`);
		items.push({ value: id, label: id, suffix: details.join(" · ") });
	}
	return items;
}

function shared(models: Model[], read: (model: Model) => string): string {
	const first = read(models[0]);
	return models.every((model) => read(model) === first) ? first : "mixed";
}

async function tokens(ctx: CommandContext, field: "contextWindow" | "maxTokens", current: string): Promise<Change | null> {
	const label = field === "contextWindow" ? "Context window" : "Max output tokens";
	while (true) {
		const input = await ctx.ui.input(`${label} · ${current} (0 clears, blank keeps)`);
		if (!input?.trim()) return null;
		const text = input.trim().replace(/[_,]/g, "");
		const value = Number(text);
		if (!/^\d+$/.test(text) || !Number.isSafeInteger(value)) {
			ctx.ui.notify("Enter a whole number of tokens, or 0 to clear.", "warning");
			continue;
		}
		return {
			description: value ? `Set ${label.toLowerCase()} to ${value}` : `Clear ${label.toLowerCase()}`,
			apply(model) {
				if (IS_OMP && field === "contextWindow" && model.maxContextWindow && value > model.maxContextWindow) {
					throw new Error(`"${model.id}" allows at most ${model.maxContextWindow} context tokens. Nothing changed.`);
				}
				if (value) model[field] = value;
				else delete model[field];
			},
		};
	}
}

function levelStatus(models: Model[], level: ReasoningLevel) {
	const enabled = models.filter((model) => enabledLevels(model).includes(level));
	if (!enabled.length) return "not enabled";
	if (enabled.length < models.length) return `${enabled.length}/${models.length} enabled`;
	const value = shared(models, (model) => providerValue(model, level));
	return value === level ? "enabled" : `enabled → ${value}`;
}

async function reasoning(ctx: CommandContext, models: Model[], current: string): Promise<Change | null> {
	const supportsMax = await supportsMaxReasoning();
	const levels = REASONING_LEVELS.filter((level) => level !== "max" || supportsMax);
	const position: Position = { focus: current };
	const addPosition: Position = { focus: levels.find((level) => models.some((m) => !enabledLevels(m).includes(level))) };
	const options: Item[] = [
		{ value: "add", label: "Add or map a level", detail: "Enable one level without changing the others" },
		{ value: "off", label: "Off", detail: "Disable reasoning" },
		...levels.map((level) => ({ value: level, label: level, detail: `Set the highest reasoning level to ${level}` })),
	];
	for (const item of options) if (item.value === current) item.suffix = "current";

	let adding = false;
	while (true) {
		const choice = adding
			? await menu(ctx, "Add or map a level", levels.map((level) => ({
				value: level, label: level, suffix: levelStatus(models, level),
			})), addPosition)
			: await menu(ctx, `Reasoning ceiling · ${current}`, options, position);
		if (!choice) {
			if (!adding) return null;
			adding = false;
			continue;
		}
		if (choice === "add") {
			adding = true;
			continue;
		}
		const level = choice as ReasoningSetting["level"];
		let value: string | undefined;
		if (level !== "off" && (adding || level === "xhigh" || level === "max")) {
			const first = providerValue(models[0], level);
			const mixed = models.some((model) => providerValue(model, level) !== first);
			const prefill = mixed || first === level ? "" : first;
			const title = `Provider value for ${level} (blank: ${mixed ? "keep each mapping" : level})`;
			const input = await editText(ctx, title, prefill);
			if (input === undefined) continue;
			value = input.trim() || (mixed ? undefined : "");
		}
		const setting = { level, value, addOnly: adding };
		return {
			description: `${adding ? "Enable" : "Set reasoning to"} ${level}${value && value !== level ? ` (${value})` : ""}`,
			apply: (model, api) => applyReasoning(model, setting, api),
		};
	}
}

async function modelChange(ctx: CommandContext, models: Model[], field: string, current: string): Promise<Change | null> {
	if (field === "contextWindow" || field === "maxTokens") return tokens(ctx, field, current);
	if (field === "reasoning") return reasoning(ctx, models, current);
	if (field === "vision") {
		const choice = await menu(ctx, `Vision · ${current}`, [
			{ value: "on", label: "On", suffix: "Text and images" },
			{ value: "off", label: "Off", suffix: "Text only" },
		], { focus: current });
		if (!choice) return null;
		return {
			description: `Turn vision ${choice}`,
			apply(model) {
				const input = new Set(model.input ?? ["text"]);
				if (choice === "on") input.add("image");
				else input.delete("image");
				model.input = input.size ? [...input] : ["text"];
			},
		};
	}
	if (field === "baseUrl") {
		const value = await editText(ctx, "Endpoint override (blank keeps, - clears)", models.length === 1 ? models[0].baseUrl : "");
		const base = value?.trim();
		if (!base) return null;
		return {
			description: base === "-" ? "Clear endpoint overrides" : "Replace endpoint overrides",
			apply(model) {
				if (base === "-") delete model.baseUrl;
				else model.baseUrl = base;
			},
		};
	}
	if (field === "headers") {
		let draft = models.length === 1 && models[0].headers ? JSON.stringify(models[0].headers) : "";
		while (true) {
			const input = await editText(ctx, "Replace headers as JSON (blank keeps, - clears)", draft);
			if (!input?.trim()) return null;
			draft = input.trim();
			if (draft === "-") return { description: "Clear headers", apply(model) { delete model.headers; } };
			try {
				const headers = JSON.parse(draft);
				if (!headers || typeof headers !== "object" || Array.isArray(headers) || Object.values(headers).some((v) => typeof v !== "string")) {
					throw new Error();
				}
				return { description: "Replace headers", apply(model) { model.headers = { ...headers }; } };
			} catch {
				ctx.ui.notify('Enter a JSON object with string values, e.g. {"x-version":"1"}.', "warning");
			}
		}
	}
	return null;
}

function targets(provider: Provider, ids: Set<string>) {
	const models = modelsOf(provider).filter((entry) => ids.has(modelIdOf(entry)));
	if (models.length !== ids.size || new Set(models.map(modelIdOf)).size !== ids.size) {
		throw new Error("Model IDs changed or are duplicated. Select the models again.");
	}
	return models.map(asModel);
}

function summary(ids: Set<string>) {
	return [...ids].slice(0, 5).join(", ") + (ids.size > 5 ? ` and ${ids.size - 5} more` : "");
}

// Resolve IDs again after the prompt. Write the entire selection once or not at all.
async function saveChange(ctx: CommandContext, id: string, ids: Set<string>, change: Change | "delete") {
	const label = ids.size === 1 ? `"${[...ids][0]}"` : `${ids.size} models`;
	if (change === "delete" || ids.size > 1) {
		const title = change === "delete" ? `Delete ${label}?` : `Edit ${label}?`;
		const action = change === "delete" ? "Remove from" : `${change.description} in`;
		if (!(await ctx.ui.confirm(title, `${action} "${id}"?\n${summary(ids)}`))) return false;
	}
	const config = loadModelsConfig();
	// A YAML alias may share the provider or model with an unselected row.
	const provider = { ...requireProvider(config, id) };
	targets(provider, ids);
	if (change === "delete") {
		provider.models = modelsOf(provider).filter((m) => !ids.has(modelIdOf(m)));
	} else {
		provider.models = modelsOf(provider).map((entry) => {
			if (!ids.has(modelIdOf(entry))) return entry;
			const model = { ...asModel(entry) };
			change.apply(model, provider.api);
			return model;
		});
	}
	config.providers[id] = provider;
	saveModelsConfig(config);
	ctx.ui.notify(`${change === "delete" ? "Deleted" : "Updated"} ${label}.`, "info");
	return true;
}

export async function editModels(ctx: CommandContext, id: string, ids: Set<string>, contextOnly = false) {
	const position: Position = {};
	while (ids.size) {
		const snapshot = requireProvider(loadModelsConfig(), id);
		const models = targets(snapshot, ids);
		const fields = [
			{ value: "reasoning", label: "Reasoning", suffix: shared(models, (m) => readModelOptions(m).reasoning) },
			{ value: "vision", label: "Vision", suffix: shared(models, (m) => readModelOptions(m).vision ? "on" : "off") },
			{ value: "contextWindow", label: "Context window", suffix: shared(models, (m) => String(m.contextWindow ?? "unset")) },
			{ value: "maxTokens", label: "Max output tokens", suffix: shared(models, (m) => String(m.maxTokens ?? "unset")) },
			{ value: "baseUrl", label: "Endpoint override", suffix: shared(models, (m) => m.baseUrl ? "set" : "unset") },
			{ value: "headers", label: "HTTP headers", suffix: shared(models, (m) => m.headers ? "set" : "unset") },
			...(contextOnly ? [] : [{ value: "match", label: "Match API & endpoint", suffix: "Per model" }]),
			{ value: "delete", label: ids.size === 1 ? "Delete model" : `Delete ${ids.size} models`, danger: true },
		];
		const title = ids.size === 1 ? `${id} / ${modelIdOf(models[0])}` : `${ids.size} selected · ${id}`;
		const field = contextOnly ? "contextWindow" : await menu(ctx, title, fields, position);
		if (!field) return;
		if (field === "delete") {
			if (await saveChange(ctx, id, ids, "delete")) return;
			continue;
		}
		if (field === "match") {
			const rows = await reviewMatches(
				ctx, snapshot, models.map((m) => ({ id: modelIdOf(m) })),
				{ mode: "stored", value: snapshot.apiKey }, undefined, id,
			);
			if (!rows) continue;
			const config = loadModelsConfig();
			let provider: Provider;
			try {
				provider = { ...unchangedProvider(config, id, snapshot) };
				targets(provider, ids);
			} catch {
				ctx.ui.notify("Provider changed. Review the models again.", "error");
				continue;
			}
			const picks = new Map(rows.map((row) => [row.model.id, row.chosen]));
			provider.models = modelsOf(provider).map((entry) => {
				const route = picks.get(modelIdOf(entry));
				return route ? applyMatch(asModel(entry), provider, route) : entry;
			});
			try {
				config.providers[id] = provider;
				saveModelsConfig(config);
				ctx.ui.notify(`Updated ${picks.size} ${picks.size === 1 ? "model" : "models"}. Open /model to select them again.`, "info");
			} catch (error) {
				ctx.ui.notify(error instanceof Error ? error.message : "Could not save models.", "error");
			}
			continue;
		}
		const current = fields.find((f) => f.value === field)?.suffix ?? "unset";
		const change = await modelChange(ctx, models, field, current);
		if (change) {
			try {
				await saveChange(ctx, id, ids, change);
			} catch (error) {
				ctx.ui.notify(error instanceof Error ? error.message : "Could not save models.", "error");
			}
		}
		if (contextOnly) return;
	}
}
