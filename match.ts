import { asModel, modelIdOf, modelsOf, type Model, type Provider } from "./config.ts";
import type { CommandContext } from "./host.ts";
import { editProfiles } from "./header-menu.ts";
import { fieldNames, mergeMetadata, optionsFor, standard, type HeaderDraft, type HeaderProfile } from "./headers.ts";
import { menu, type Position } from "./picker.ts";
import { canTest, testCandidates, testRoutes, type ProbeKey } from "./probe.ts";
import {
	INVALID_BASE, TEST_PROMPT, TEST_TOKENS, isProviderApi, rankRoutes, routeFor, sameEndpoint, suggestedReason,
	type ListedModel, type MatchRow, type Route,
} from "./routing.ts";

function suggest(provider: Provider, model: ListedModel, saved: Model | undefined, listBase: string | undefined, ollama: boolean, draft: HeaderDraft, listed?: HeaderProfile): MatchRow | null {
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
	const savedHeaders = blocked ? {} : mergeMetadata(provider.headers, saved?.headers);
	const row: MatchRow = { model, routes, chosen, blocked, reason, include: !blocked, state: blocked ? "skipped" : "suggested",
		draft, savedHeaders, profiles: [standard], profile: standard };
	if (!blocked) setProfiles(row, draft, listed);
	return row;
}

async function changeRow(ctx: CommandContext, row: MatchRow, shared: HeaderDraft, listed?: HeaderProfile) {
	const canToggle = row.state !== "skipped" && row.state !== "failed";
	const items = row.routes.map(({ api, baseUrl }) => ({ value: api, label: api, detail: baseUrl, suffix: baseUrl }));
	const choice = await menu(ctx, `${row.model.id} · ${row.chosen.baseUrl}`, [
		...(canToggle ? [{ value: "toggle", label: row.include ? "Exclude" : "Include" }] : []),
		...(row.conflict ? [] : items),
		...(row.headerOverride ? [{ value: "inherit", label: "Use shared profiles" }] : []),
		...(!row.blocked ? [{ value: "headers", label: "Headers…", suffix: row.profile.label }] : []),
	]);
	if (choice === "headers" || choice === "inherit") {
		const draft = choice === "inherit" ? shared : await editProfiles(ctx, row.draft, true);
		if (draft) {
			row.headerOverride = choice !== "inherit";
			setProfiles(row, draft, listed, true);
		}
		return;
	}
	if (choice === "toggle") {
		row.include = !row.include;
		if (!row.include) return;
	}
	const chosen = row.routes.find((route) => route.api === choice);
	if ((row.include || chosen) && !row.blocked && !row.headerOverride && row.draft !== shared) {
		setProfiles(row, shared, listed, true);
		if (row.conflict) return;
	}
	if (chosen) {
		row.chosen = chosen;
		row.manual = true;
		row.include = true;
		row.state = "manual";
		row.reason = row.blocked ? "custom endpoint or auth" : "Selected manually";
	}
}

function setProfiles(row: MatchRow, draft: HeaderDraft, listed?: HeaderProfile, changed = false) {
	row.draft = draft;
	try {
		row.profiles = optionsFor(draft, "inference", row.savedHeaders, listed);
	} catch {
		row.conflict = true;
		row.include = false;
		row.state = "skipped";
		row.reason = "Header conflict · choose another profile";
		row.profiles = [];
		row.profile = standard;
		return;
	}
	row.conflict = false;
	row.profile = row.profiles[0];
	if (changed) {
		row.include = true;
		row.state = row.manual ? "manual" : "suggested";
		row.reason = "Headers changed · not tested";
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
		`Metadata: ${fieldNames(eligible.flatMap((row) => row.profiles))}`,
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
	draft: HeaderDraft = { profiles: [] }, listed?: HeaderProfile,
): Promise<MatchRow[] | null> {
	const existing = new Map(modelsOf(provider).map((entry) => [modelIdOf(entry), asModel(entry)]));
	const rows = new Map<string, MatchRow>();
	for (const model of models) {
		let row: MatchRow | null;
		try {
			row = suggest(provider, model, existing.get(model.id), listBase, ollama, draft, listed);
		} catch (error) {
			ctx.ui.notify(error instanceof Error && error.message === INVALID_BASE ? INVALID_BASE : "Conflicting headers. Unsupported by this host.", "warning");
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
				suffix: `${row.state[0].toUpperCase()}${row.state.slice(1)} · ${row.chosen.api} · ${row.profile.label}`,
				detail: [row.reason, row.headerOverride ? "Individual override" : "",
					listed?.scope === "both" && listed.id === row.profile.id && listed.id !== standard.id && row.state !== "tested"
						? "Discovery verified · inference unverified" : "", row.chosen.baseUrl, fieldNames([row.profile])].filter(Boolean).join(" · "),
			})),
			{ value: "headers", label: "Headers…", detail: "Selected rows only · keeps individual overrides · clears affected tests" },
		], position);
		if (!action) return null;
		const row = rows.get(action);
		if (row) {
			await changeRow(ctx, row, draft, listed);
		} else if (action === "headers") {
			const next = await editProfiles(ctx, draft, true);
			if (next) {
				draft = next;
				for (const item of selected) {
					if (!item.blocked && !item.headerOverride) setProfiles(item, draft, listed, true);
				}
			}
		} else if (!selected.length) {
			ctx.ui.notify("Select at least one model.", "warning");
		} else if (action === "test") {
			const results = await confirmTest(ctx, selected, key);
			for (const result of results ?? []) rows.set(`model:${result.model.id}`, result);
		} else if (action === "apply") {
			const changed = selected.filter(({ model, chosen }) => {
				const old = existing.get(model.id);
				return old && ((old.api ?? provider.api) !== chosen.api || !sameEndpoint(old.baseUrl ?? provider.baseUrl, chosen.baseUrl));
			});
			const untested = selected.filter((item) => item.state !== "tested").length;
			const destinations = new Set(selected.map(({ chosen }) => `${chosen.api} · ${chosen.baseUrl}`));
			const message = [`${plain(providerName)} · ${selected.length} models · ${untested} untested · ${changed.length} existing routes changed`, ...destinations];
			for (const item of selected) {
				const names = Object.keys(item.profile.headers).filter((name) => !Object.hasOwn(item.savedHeaders, name));
				if (names.length) message.push(`${plain(item.model.id)} · ${item.profile.label} · add model headers: ${names.join(", ")}`);
			}
			if (await ctx.ui.confirm("Apply API matches?", message.join("\n"))) return selected;
		}
	}
}
