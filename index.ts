import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { loadModelsConfig, MODELS_PATH, modelIdOf, modelsOf, requireProvider, type Provider } from "./config.ts";
import { initHost, type CommandContext } from "./host.ts";
import { editModels, modelItems } from "./models.ts";
import { pick, type Item, type Position } from "./picker.ts";
import { addModels, addProvider, canProbe, deleteProvider, renameProvider } from "./providers.ts";

type Entry = Item & { providerId?: string };
type ProviderState = { list: Position; actions: Position; selected: Set<string> };

function providerRow(id: string, provider: Provider): Entry {
	const count = modelsOf(provider).length;
	return {
		value: `provider:${id}`, providerId: id, label: id,
		suffix: `${count} model${count === 1 ? "" : "s"} · ${provider.api ?? "custom"}`,
		detail: provider.baseUrl ?? "No endpoint set",
	};
}

async function providerActions(ctx: CommandContext, id: string, position: Position): Promise<string | null> {
	while (true) {
		const provider = requireProvider(loadModelsConfig(), id);
		const ids = new Set(modelsOf(provider).map(modelIdOf).filter(Boolean));
		const actions: Item[] = [];
		if (canProbe(provider)) actions.push({ value: "probe", label: "Re-probe for new models", suffix: "F5" });
		actions.push({ value: "manual", label: "Add models manually", suffix: "Ctrl+N" });
		if (ids.size) actions.push({ value: "context", label: "Set context window for all models", suffix: `${ids.size} total` });
		actions.push(
			{ value: "rename", label: "Rename provider" },
			{ value: "delete", label: "Delete provider", danger: true, detail: `Also removes all ${ids.size} models` },
		);
		const choice = await pick(ctx, `Provider actions · ${id}`, actions, {
			mode: "actions", position, confirm: "choose", canProbe: canProbe(provider),
		});
		if (!choice) return id;
		const action = choice.action === "open" ? choice.item.value : choice.action;
		if (action === "rename") {
			const renamed = await renameProvider(ctx, id);
			if (renamed !== id) return renamed;
		} else if (action === "delete") {
			if (await deleteProvider(ctx, id)) return null;
		} else if (action === "context") {
			await editModels(ctx, id, ids, true);
		} else if (action === "manual" || action === "add" || action === "probe") {
			await addModels(ctx, id, action === "probe" ? "probe" : "manual");
		}
	}
}

async function modelList(ctx: CommandContext, id: string, state: ProviderState): Promise<string | null> {
	while (true) {
		const provider = requireProvider(loadModelsConfig(), id);
		const items = modelItems(provider);
		const ids = new Set(items.map((item) => item.value));
		for (const value of state.selected) if (!ids.has(value)) state.selected.delete(value);
		const choice = await pick(ctx, `Models · ${id}`, items, {
			mode: "models", position: state.list, selected: state.selected, confirm: "edit", canProbe: canProbe(provider),
			empty: "No models. Ctrl+N adds models.",
		});
		if (!choice) return id;
		if (choice.action === "actions") {
			const next = await providerActions(ctx, id, state.actions);
			if (!next) return null;
			id = next;
		} else if (choice.action === "open") {
			await editModels(ctx, id, state.selected.size ? state.selected : new Set([choice.item.value]));
		} else {
			await addModels(ctx, id, choice.action === "probe" ? "probe" : "manual");
		}
	}
}

async function manage(ctx: CommandContext, search: string) {
	const home: Position = { query: search };
	const positions = new Map<string, ProviderState>();
	while (true) {
		const { providers } = loadModelsConfig();
		const ids = Object.keys(providers).sort((a, b) => a.localeCompare(b));
		const entries = ids.map((id) => providerRow(id, providers[id]));
		entries.push({ value: "add", label: "+ Add provider", detail: "OpenAI Chat or Responses, Claude Messages, Gemini native or Ollama", searchText: "" });
		const choice = await pick(ctx, "Better custom · Providers", entries, {
			mode: "providers", position: home,
			// A model hit goes straight to its editor, even across providers.
			searchRows: () => ids.flatMap((id) => modelsOf(providers[id]).map(modelIdOf).filter(Boolean).map((modelId) => ({
				value: JSON.stringify([id, modelId]), label: modelId, owner: id,
			}))),
		});
		if (!choice) return;
		const entry = choice.item;
		const id = entry?.providerId ?? entry?.owner;
		if (choice.action === "actions" && !id) continue;
		if (choice.action === "add" || !id) {
			const added = await addProvider(ctx);
			if (added) Object.assign(home, { query: "", focus: `provider:${added}` });
			continue;
		}
		const state = positions.get(id) ?? { list: {}, actions: {}, selected: new Set<string>() };
		positions.set(id, state);
		let next: string | null = id;
		if (choice.action === "actions") next = await providerActions(ctx, id, state.actions);
		else if (entry?.owner) await editModels(ctx, id, new Set([entry.label]));
		else next = await modelList(ctx, id, state);
		if (next !== id) {
			positions.delete(id);
			if (next) {
				positions.set(next, state);
				Object.assign(home, { query: "", focus: `provider:${next}` });
			}
		}
	}
}

export default async function betterCustom(pi: ExtensionAPI) {
	await initHost();
	pi.registerCommand("better-custom", {
		description: "Find providers and models, add providers, or edit models in bulk",
		handler: async (args, ctx) => {
			try {
				await manage(ctx, args?.trim() ?? "");
			} catch (error) {
				ctx.ui.notify(`Could not manage ${MODELS_PATH}: ${error instanceof Error ? error.message : String(error)}`, "error");
			}
		},
	});
}
