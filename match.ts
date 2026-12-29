import { asModel, modelIdOf, modelsOf, type Model, type Provider } from "./config.ts";
import type { CommandContext } from "./host.ts";
import { menu, type Position } from "./picker.ts";
import { canTest, testCandidates, testRoutes, type ProbeKey } from "./probe.ts";
import {
	INVALID_BASE, TEST_PROMPT, TEST_TOKENS, isProviderApi, rankRoutes, routeFor, suggestedReason,
	type ListedModel, type MatchRow, type Route,
} from "./routing.ts";

function suggest(provider: Provider, model: ListedModel, saved: Model | undefined, listBase?: string, ollama = false): MatchRow | null {
	const api = saved?.api ?? provider.api;
	const base = saved?.baseUrl ?? provider.baseUrl;
	if (!base || !isProviderApi(api)) return null;
	const current = routeFor(provider.baseUrl ?? base, isProviderApi(provider.api) ? provider.api : api);
	let override: Route | undefined;
	if (saved?.api || saved?.baseUrl) {
		try {
			override = routeFor(base, api);
		} catch {
			// Invalid overrides must not be displayed or tested. Offer the provider routes manually.
		}
	}
	let routes = rankRoutes(model.id, current, listBase, override);
	if (ollama) routes = routes.filter((route) => route.api === "openai-completions");
	const chosen = routes[0];
	const blocked = !canTest(provider, saved, routes);
	const reason = blocked ? "custom endpoint or auth" : ollama ? "Ollama" : suggestedReason(model.id, current, chosen, override);
	return { model, routes, chosen, blocked, reason, include: !blocked, state: blocked ? "skipped" : "suggested" };
}

async function changeRow(ctx: CommandContext, row: MatchRow) {
	const canToggle = row.state !== "skipped" && row.state !== "failed";
	const items = row.routes.map(({ api, baseUrl }) => ({ value: api, label: api, detail: baseUrl, suffix: baseUrl }));
	const choice = await menu(ctx, `${row.model.id} · ${row.chosen.baseUrl}`, [
		...(canToggle ? [{ value: "toggle", label: row.include ? "Exclude" : "Include" }] : []),
		...items,
	]);
	if (choice === "toggle") row.include = !row.include;
	const chosen = row.routes.find((route) => route.api === choice);
	if (chosen) {
		row.chosen = chosen;
		row.manual = true;
		row.include = true;
		row.state = "manual";
		row.reason = row.blocked ? "custom endpoint or auth" : "Selected manually";
	}
}

function plain(value: string) {
	return value.replace(/[\x00-\x1f\x7f-\x9f]/g, "�");
}

async function confirmTest(ctx: CommandContext, selected: MatchRow[], key: ProbeKey) {
	const eligible = selected.filter((row) => !row.blocked);
	if (!eligible.length) {
		ctx.ui.notify("Skipped · custom endpoint or auth", "warning");
		return null;
	}
	const origin = new URL(eligible[0].chosen.baseUrl).origin;
	const count = eligible.reduce((sum, row) => sum + testCandidates(row).length, 0);
	const message = [
		`${origin} · ${eligible.length} models · up to ${count} POST requests`,
		`Prompt: ${TEST_PROMPT} · ${TEST_TOKENS} tokens per request`,
		"Requests may incur charges. Tested means only this minimal prompt succeeded.",
	].join("\n");
	if (!(await ctx.ui.confirm("Test selected models?", message))) return null;
	try {
		return await testRoutes(ctx, selected, key);
	} catch (error) {
		ctx.ui.notify(error instanceof Error ? error.message : "Request failed", "warning");
		return null;
	}
}

export async function reviewMatches(
	ctx: CommandContext, provider: Provider, models: ListedModel[], key: ProbeKey, listBase?: string,
	providerName = provider.baseUrl ?? "Provider", ollama = provider.apiKey === "ollama",
): Promise<MatchRow[] | null> {
	const existing = new Map(modelsOf(provider).map((entry) => [modelIdOf(entry), asModel(entry)]));
	const rows = new Map<string, MatchRow>();
	for (const model of models) {
		let row: MatchRow | null;
		try {
			row = suggest(provider, model, existing.get(model.id), listBase, ollama);
		} catch {
			ctx.ui.notify(INVALID_BASE, "warning");
			return null;
		}
		if (!row) {
			ctx.ui.notify("No supported API and endpoint for matching.", "warning");
			return null;
		}
		rows.set(`model:${model.id}`, row);
	}
	const position: Position = {};
	while (true) {
		const selected = [...rows.values()].filter((row) => row.include);
		const action = await menu(ctx, `Review API matches · ${providerName}`, [
			{ value: "test", label: "Test selected", detail: "Optional · sends a short prompt after confirmation" },
			{ value: "apply", label: `Apply selected (${selected.length})`, detail: "Review changes before saving" },
			...Array.from(rows, ([value, row]) => ({
				value, label: `[${row.include ? "x" : " "}] ${row.model.id}`,
				suffix: `${row.state[0].toUpperCase()}${row.state.slice(1)} · ${row.chosen.api}`,
				detail: `${row.chosen.baseUrl} · ${row.reason}`,
			})),
		], position);
		if (!action) return null;
		const row = rows.get(action);
		if (row) {
			await changeRow(ctx, row);
		} else if (!selected.length) {
			ctx.ui.notify("Select at least one model.", "warning");
		} else if (action === "test") {
			const results = await confirmTest(ctx, selected, key);
			for (const result of results ?? []) rows.set(`model:${result.model.id}`, result);
		} else if (action === "apply") {
			const changed = selected.filter(({ model, chosen }) => {
				const old = existing.get(model.id);
				return old && ((old.api ?? provider.api) !== chosen.api || (old.baseUrl ?? provider.baseUrl) !== chosen.baseUrl);
			});
			const untested = selected.filter((item) => item.state !== "tested").length;
			const destinations = new Set(selected.map(({ chosen }) => `${chosen.api} · ${chosen.baseUrl}`));
			const message = [`${plain(providerName)} · ${selected.length} models · ${untested} untested · ${changed.length} existing routes changed`, ...destinations];
			if (await ctx.ui.confirm("Apply API matches?", message.join("\n"))) return selected;
		}
	}
}
