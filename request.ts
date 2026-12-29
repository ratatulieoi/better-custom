import { attempts, type HeaderProfile } from "./headers.ts";
import {
	authHeaders, authKind, buildTestRequest, hasOutput, hasVersion, parseModels, routeFor,
	type AuthKind, type ListedModel, type MatchRow, type Route,
} from "./routing.ts";

export const RESPONSE_LIMIT = 1024 * 1024;
export const DISCOVERY_LIMIT = 6;
export type HostKind = "pi" | "omp";

export class RequestError extends Error {
	constructor(message: string) {
		super(message);
		this.name = "RequestError";
	}
}

export type Discovery = { models: ListedModel[]; listBase: string; profile: HeaderProfile };

export async function readLimitedText(response: Response, limit = RESPONSE_LIMIT): Promise<string> {
	const reader = response.body?.getReader();
	if (!reader) return "";
	const decoder = new TextDecoder();
	let body = "";
	let size = 0;
	while (true) {
		const { done, value } = await reader.read();
		if (done) return body + decoder.decode();
		size += value.byteLength;
		if (size > limit) {
			await reader.cancel().catch(() => {});
			throw new RequestError("Response too large");
		}
		body += decoder.decode(value, { stream: true });
	}
}

export function listBases(route: Route): string[] {
	const baseUrl = route.baseUrl.replace(/\/+$/, "");
	if (route.api === "google-generative-ai") return [baseUrl];
	if (route.api === "anthropic-messages") return [...new Set([`${baseUrl}/v1`, baseUrl])];
	let path = "/";
	try {
		path = new URL(baseUrl).pathname;
	} catch {
		// Keep the root fallback for malformed values; the request itself will fail safely.
	}
	if (hasVersion(path)) return [baseUrl];
	const bases = [baseUrl, `${baseUrl}/v1`];
	if (path === "/") bases.push(`${baseUrl}/v1beta`);
	return [...new Set(bases)];
}

type DiscoveryUnit = { base: string; profile: HeaderProfile };

export function discoveryQueue(route: Route, profiles: HeaderProfile[]): DiscoveryUnit[] {
	const bases = listBases(route);
	if (!profiles.length) return [];
	const queue: DiscoveryUnit[] = [];
	for (let round = 0; round < profiles.length; round++) {
		for (const [index, base] of bases.entries()) {
			const slot = round === 0 ? 0 : 1 + ((index + round - 1) % (profiles.length - 1));
			const profile = profiles[slot];
			if (profile) queue.push({ base, profile });
		}
	}
	return queue;
}

export type DiscoverOptions = {
	route: Route;
	token?: string;
	profiles: HeaderProfile[];
	signal: AbortSignal;
	fetch?: typeof fetch;
};

export async function discoverModels(options: DiscoverOptions): Promise<Discovery> {
	const { token, profiles, signal } = options;
	const fetchImpl = options.fetch ?? globalThis.fetch;
	const route = routeFor(options.route.baseUrl, options.route.api);
	const queue = discoveryQueue(route, profiles);
	const total = queue.length;
	let used = 0;
	let failure = "The endpoint returned no models.";
	for (let index = 0; index < queue.length; index++) {
		const { base, profile } = queue[index];
		const firstKind: AuthKind = base.endsWith("/v1beta") ? "google" : authKind(route.api);
		const kinds: AuthKind[] = token ? [firstKind, firstKind === "bearer" ? "anthropic" : "bearer"] : [firstKind];
		for (let attempt = 0; attempt < kinds.length; attempt++) {
			signal.throwIfAborted();
			if (used >= DISCOVERY_LIMIT) {
				const remaining = total - index;
				throw new RequestError(`Incomplete · Request limit reached (${remaining} remaining)`);
			}
			used++;
			const kind = kinds[attempt];
			const headers = {
				accept: "application/json",
				"accept-encoding": "identity",
				...profile.headers,
				...(token ? authHeaders(kind, token) : {}),
			};
			const response = await fetchImpl(`${base}/models`, { headers, signal, redirect: "error" });
			if (!response.ok) {
				void response.body?.cancel().catch(() => {});
				const status = response.status;
				failure = `/models returned HTTP ${status}.`;
				if (status === 401 || status === 403) {
					if (token && attempt < kinds.length - 1) continue;
					const remaining = total - index - 1;
					if (remaining > 0) throw new RequestError(`Incomplete · Authentication rejected (${remaining} remaining)`);
					throw new RequestError("Authentication rejected");
				}
				if (status === 400 || status === 404 || status === 405) break;
				throw new RequestError(failure);
			}
			const body = await readLimitedText(response);
			let json: unknown;
			try {
				json = JSON.parse(body);
			} catch {
				failure = "The /models response was not valid JSON.";
				break;
			}
			const models = parseModels(json);
			if (models.length) return { models, listBase: base, profile };
			failure = "The endpoint returned no models.";
			break;
		}
	}
	throw new RequestError(failure);
}

function isOfficialAnthropic(baseUrl: string): boolean {
	try {
		return new URL(baseUrl).hostname.toLowerCase() === "api.anthropic.com";
	} catch {
		return false;
	}
}

function testAuthKind(route: Route, token: string | undefined, host: HostKind): AuthKind | "none" {
	if (!token) return "none";
	if (route.api === "anthropic-messages" && host === "omp" && !isOfficialAnthropic(route.baseUrl)) return "bearer";
	return authKind(route.api);
}

// OMP 19.8 sends Bearer for custom Messages endpoints while Pi uses x-api-key.
export function testRequest(route: Route, id: string, token: string | undefined, host: HostKind): { url: string; init: RequestInit } {
	const normalized = routeFor(route.baseUrl, route.api);
	const built = buildTestRequest(normalized, id, token);
	if (normalized.api !== "anthropic-messages" || host !== "omp" || isOfficialAnthropic(normalized.baseUrl)) return built;
	const headers = { ...(built.init.headers as Record<string, string>) };
	delete headers["x-api-key"];
	delete headers.authorization;
	if (token) headers.authorization = `Bearer ${token}`;
	return { url: built.url, init: { ...built.init, headers } };
}

export function candidatesFor(row: MatchRow) {
	if (row.blocked) return [];
	return attempts(row.manual ? [row.chosen] : row.routes, row.profiles);
}

export function fullCandidates(row: MatchRow): number {
	const routes = row.manual ? 1 : row.routes.length;
	return routes * row.profiles.length;
}

export type TestRowOptions = {
	signal: AbortSignal;
	host: HostKind;
	fetch?: typeof fetch;
	progress?: (label: string) => void;
};

// Only the first usable response wins. A terminal failure stops the entire batch.
export async function testModelRow(row: MatchRow, token: string | undefined, options: TestRowOptions): Promise<"continue" | "stop"> {
	const { signal, host } = options;
	const fetchImpl = options.fetch ?? globalThis.fetch;
	const candidates = candidatesFor(row);
	const full = fullCandidates(row);
	const denied = new Set<string>();
	let denial = false;
	let fetched = 0;
	let lastDetail = "";
	row.state = "failed";
	row.include = false;
	for (const { route, profile } of candidates) {
		if (denial && profile !== row.profiles[0]) continue;
		const kind = testAuthKind(route, token, host);
		if (denied.has(kind)) continue;
		signal.throwIfAborted();
		options.progress?.(`${route.api} · ${profile.label}`);
		const { url, init } = testRequest(route, row.model.id, token, host);
		const headers = new Headers(init.headers);
		for (const [name, value] of Object.entries(profile.headers)) headers.set(name, value);
		const res = await fetchImpl(url, { ...init, headers, signal });
		fetched++;
		if (!res.ok) {
			void res.body?.cancel().catch(() => {});
			lastDetail = `HTTP ${res.status}`;
			if (res.status === 401 || res.status === 403) {
				denied.add(kind);
				denial = true;
				continue;
			}
			if (![400, 404, 405, 415, 422].includes(res.status)) {
				row.reason = `HTTP ${res.status}`;
				return "stop";
			}
			continue;
		}
		const sse = /^text\/event-stream\b/i.test(res.headers.get("content-type") ?? "");
		let body: string;
		try {
			body = await readLimitedText(res);
		} catch (error) {
			if (error instanceof RequestError) {
				row.reason = error.message;
				return "stop";
			}
			throw error;
		}
		if (!hasOutput(route.api, body, sse)) {
			lastDetail = "No usable output";
			continue;
		}
		row.profile = profile;
		row.chosen = route;
		row.include = true;
		row.state = "tested";
		row.reason = "Minimal prompt succeeded";
		return "continue";
	}
	const remaining = Math.max(0, full - fetched);
	if (denial) {
		row.reason = remaining > 0
			? `Incomplete · Authentication rejected (${remaining} remaining)`
			: "Authentication rejected";
	} else if (remaining > 0) {
		row.reason = `Incomplete · Request limit reached (${remaining} remaining)`;
	} else {
		row.reason = lastDetail && full <= 1 ? lastDetail : "No matching profile";
	}
	return "continue";
}
