import type { ProviderApi } from "./config.ts";
import type { HeaderDraft, HeaderProfile, Metadata } from "./headers.ts";

export type Route = { api: ProviderApi; baseUrl: string };
export const INVALID_BASE = "Enter a base URL without credentials, query or fragment.";

export function isProviderApi(api?: string): api is ProviderApi {
	return api === "openai-completions" || api === "openai-responses" || api === "anthropic-messages" || api === "google-generative-ai";
}

function hasExplicitScheme(input: string): boolean {
	return /^[a-z]+:\/\//i.test(input.trim());
}

export function addDefaultScheme(input: string): string {
	if (hasExplicitScheme(input)) return input;
	const lower = input.toLowerCase();
	const isLocal =
		lower.startsWith("localhost") ||
		lower.startsWith("127.") ||
		lower.startsWith("0.0.0.0") ||
		lower.startsWith("10.") ||
		lower.startsWith("192.168.") ||
		lower.startsWith("172.16.") ||
		lower.startsWith("172.17.") ||
		lower.startsWith("172.18.") ||
		lower.startsWith("172.19.") ||
		lower.startsWith("172.20.") ||
		lower.startsWith("172.21.") ||
		lower.startsWith("172.22.") ||
		lower.startsWith("172.23.") ||
		lower.startsWith("172.24.") ||
		lower.startsWith("172.25.") ||
		lower.startsWith("172.26.") ||
		lower.startsWith("172.27.") ||
		lower.startsWith("172.28.") ||
		lower.startsWith("172.29.") ||
		lower.startsWith("172.30.") ||
		lower.startsWith("172.31.") ||
		lower.startsWith("[");
	return `${isLocal ? "http" : "https"}://${input}`;
}

function stripSuffix(pathname: string, suffix: string): string {
	return pathname.endsWith(suffix) ? pathname.slice(0, -suffix.length) || "/" : pathname;
}

export function routeFor(input: string, api: ProviderApi): Route {
	const raw = input.trim();
	let url: URL;
	try {
		url = new URL(addDefaultScheme(raw));
	} catch {
		throw new Error(INVALID_BASE);
	}
	if (!/^https?:$/.test(url.protocol) || url.username || url.password || /[?#\s\\\x00-\x1f\x7f]/.test(raw) ||
		/^(?:https?:\/\/)?[^/]*@/i.test(raw)) throw new Error(INVALID_BASE);
	let path = stripSuffix(url.pathname.replace(/\/+$/, ""), "/models");
	if (api === "anthropic-messages") {
		path = stripSuffix(stripSuffix(path, "/messages"), "/v1");
	} else if (api === "google-generative-ai") {
		path = path.replace(/\/models\/[^/:]+(?::(?:streamGenerateContent|generateContent))?$/, "");
		if (!hasVersion(path)) path = `${path.replace(/\/+$/, "")}/v1beta`;
	} else {
		path = path.replace(/\/(?:chat\/completions|responses|completions)$/, "");
	}
	return { api, baseUrl: url.origin + path.replace(/\/+$/, "") };
}

export function sameEndpoint(left: string | undefined, right: string): boolean {
	return left?.replace(/\/+$/, "") === right;
}

export function hasVersion(path: string) {
	return /\/v\d+(?:(?:alpha|beta)\d*)?$/i.test(path);
}

export function convertRoute(from: Route, api: ProviderApi): Route {
	if (from.api === api) return from;
	let base = from.baseUrl;
	if (api === "anthropic-messages") base = base.replace(/\/v1beta$/, "");
	else if (api === "google-generative-ai") base = base.replace(/\/v1$/, "/v1beta");
	else {
		base = base.replace(/\/v1beta$/, "/v1");
		if ((from.api === "anthropic-messages" || from.api === "google-generative-ai") && new URL(base).pathname === "/") base += "/v1";
	}
	return routeFor(base, api);
}

export type ListedModel = {
	id: string;
	name?: string;
	owner?: string;
	input?: ("text" | "image")[];
	reasoning?: boolean;
};

function object(value: unknown): Record<string, unknown> | undefined {
	return value !== null && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}

function text(value: unknown) {
	return typeof value === "string" ? value.trim() : "";
}

export function parseModels(json: unknown): ListedModel[] {
	const root = object(json);
	const list = Array.isArray(json) ? json : Array.isArray(root?.data) ? root.data : root?.models;
	if (!Array.isArray(list)) return [];
	const models = new Map<string, ListedModel>();
	for (const item of list) {
		const info = object(item);
		const explicit = text(info?.id);
		let id = text(item) || explicit || text(info?.name);
		if (list === root?.models || (!explicit && info)) id = id.replace(/^models\//, "").trim();
		if (!id || /[\x00-\x1f\x7f-\x9f]/.test(id) || models.has(id)) continue;
		const model: ListedModel = { id };
		const name = text(info?.display_name) || text(info?.displayName);
		const owner = text(info?.owned_by) || text(info?.owner);
		if (name) model.name = name;
		if (owner) model.owner = owner;
		const input = info?.input;
		if (Array.isArray(input) && input.includes("text") && input.every((part) => part === "text" || part === "image")) {
			model.input = input.includes("image") ? ["text", "image"] : ["text"];
		}
		if (typeof info?.reasoning === "boolean") model.reasoning = info.reasoning;
		models.set(id, model);
	}
	return [...models.values()].sort((a, b) => a.id.localeCompare(b.id));
}

export type AuthKind = "bearer" | "anthropic" | "google";

export function authKind(api: ProviderApi): AuthKind {
	if (api === "anthropic-messages") return "anthropic";
	if (api === "google-generative-ai") return "google";
	return "bearer";
}

export function authHeaders(kind: AuthKind, token?: string): Record<string, string> {
	const headers: Record<string, string> = {};
	if (kind === "anthropic") headers["anthropic-version"] = "2023-06-01";
	if (token) {
		if (kind === "bearer") headers.authorization = `Bearer ${token}`;
		else headers[kind === "google" ? "x-goog-api-key" : "x-api-key"] = token;
	}
	return headers;
}

export type MatchRow = {
	model: ListedModel;
	routes: Route[];
	chosen: Route;
	state: "suggested" | "tested" | "failed" | "manual" | "skipped";
	reason: string;
	include: boolean;
	manual?: boolean;
	blocked?: boolean;
	draft: HeaderDraft;
	savedHeaders: Metadata;
	headerOverride?: boolean;
	conflict?: boolean;
	profiles: HeaderProfile[];
	profile: HeaderProfile;
};

function safeGoogleId(id: string) {
	return /^[A-Za-z0-9._-]+$/.test(id) && id !== "." && id !== "..";
}

function hint(id: string, current: Route): { api: ProviderApi; reason: string } {
	const rules: [RegExp, ProviderApi][] = [
		[/claude|sonnet|opus|haiku/i, "anthropic-messages"],
		[/gemini/i, "google-generative-ai"],
		[/codex|^gpt-5|^o[134](-|$)/i, "openai-responses"],
		[/deepseek|qwen|qwq|glm|kimi|moonshot/i, "openai-completions"],
	];
	for (const [pattern, api] of rules) {
		const match = id.match(pattern);
		if (match) return { api, reason: `Model ID: ${match[0]}` };
	}
	const url = current.baseUrl.toLowerCase();
	if (/generativelanguage\.googleapis\.com|\/v1beta\b/.test(url)) return { api: "google-generative-ai", reason: "Google endpoint" };
	if (url.includes("anthropic")) return { api: "anthropic-messages", reason: "Anthropic endpoint" };
	if (url.includes("codex")) return { api: "openai-responses", reason: "Codex endpoint" };
	return { api: current.api, reason: "Provider default" };
}

export function rankRoutes(id: string, current: Route, listBase?: string, override?: Route): Route[] {
	const order: ProviderApi[] = [hint(id, current).api, current.api, "openai-completions", "openai-responses", "anthropic-messages", "google-generative-ai"];
	const routes: Route[] = [];
	if (override && (override.api !== "google-generative-ai" || safeGoogleId(id))) routes.push(override);
	for (const api of order) {
		if (routes.some((route) => route.api === api) || (api === "google-generative-ai" && !safeGoogleId(id))) continue;
		if (authKind(api) === "bearer" && listBase === `${current.baseUrl}/v1`) routes.push({ api, baseUrl: listBase });
		else routes.push(convertRoute(current, api));
	}
	return routes;
}

export function suggestedReason(id: string, current: Route, chosen: Route, override?: Route) {
	if (chosen === override) return "Saved override";
	const match = hint(id, current);
	return chosen.api === match.api ? match.reason : "Provider default";
}

export const TEST_PROMPT = "Reply with exactly: OK";
export const TEST_TOKENS = 64;

export function buildTestRequest(route: Route, id: string, token?: string): { url: string; init: RequestInit } {
	const { api, baseUrl } = routeFor(route.baseUrl, route.api);
	let path: string;
	let payload: object;
	if (api === "google-generative-ai") {
		if (!safeGoogleId(id)) throw new Error("Invalid Gemini model ID.");
		path = `/models/${id}:streamGenerateContent?alt=sse`;
		payload = {
			contents: [{ role: "user", parts: [{ text: TEST_PROMPT }] }],
			generationConfig: { maxOutputTokens: TEST_TOKENS },
		};
	} else if (api === "openai-responses") {
		path = "/responses";
		payload = { model: id, input: TEST_PROMPT, max_output_tokens: TEST_TOKENS, store: false, stream: true };
	} else {
		path = api === "anthropic-messages" ? "/v1/messages" : "/chat/completions";
		payload = { model: id, messages: [{ role: "user", content: TEST_PROMPT }], max_tokens: TEST_TOKENS, stream: true };
	}
	const headers = { "content-type": "application/json", ...authHeaders(authKind(api), token) };
	return { url: baseUrl + path, init: { method: "POST", redirect: "error", headers, body: JSON.stringify(payload) } };
}

function someBlock(list: unknown, check: (block: Record<string, unknown>) => boolean): boolean {
	return Array.isArray(list) && list.some((item) => {
		const block = object(item);
		return block && check(block);
	});
}

function containsOutput(api: ProviderApi, event: Record<string, unknown>): boolean {
	const hasText = (part: Record<string, unknown>) => !!text(part.text);
	switch (api) {
		case "openai-completions": {
			const choice = Array.isArray(event.choices) && object(event.choices[0]);
			return !!choice && someBlock([choice.delta, choice.message], (part) =>
				!!(text(part.content) || text(part.reasoning_content) || text(part.reasoning)));
		}
		case "openai-responses": {
			if (["response.output_text.delta", "response.reasoning_summary_text.delta", "response.reasoning.delta"].includes(text(event.type))) {
				return !!text(event.delta);
			}
			const result = event.type === "response.completed" ? object(event.response) : event;
			return !!text(result?.output_text) || someBlock(result?.output, (item) =>
				someBlock(item.content, hasText) || someBlock(item.summary, hasText));
		}
		case "anthropic-messages": {
			const content = event.type === "content_block_delta" ? [event.delta] : event.content;
			return someBlock(content, (part) => hasText(part) || !!text(part.thinking));
		}
		case "google-generative-ai":
			return someBlock(event.candidates, (candidate) => someBlock(object(candidate.content)?.parts, hasText));
	}
}

export function hasOutput(api: ProviderApi, body: string, sse: boolean): boolean {
	let found = false;
	function consume(raw: string, eventName?: string): boolean {
		const parsed: unknown = JSON.parse(raw);
		if (Array.isArray(parsed) && api !== "google-generative-ai") return false;
		for (const value of Array.isArray(parsed) ? parsed : [parsed]) {
			const event = object(value);
			const response = object(event?.response);
			if (!event || event.error || response?.error || event.status === "failed" || response?.status === "failed" ||
				event.type === "error" || event.type === "response.failed") return false;
			if (eventName && !event.type) event.type = eventName;
			found ||= containsOutput(api, event);
		}
		return true;
	}
	try {
		if (!sse) return consume(body) && found;
		// Inspect the entire stream: an error after a valid delta invalidates the test.
		for (const block of body.split(/\r?\n\r?\n/)) {
			const data: string[] = [];
			let name = "";
			for (const line of block.split(/\r?\n/)) {
				if (line.startsWith("event:")) name = line.slice(6).trim();
				if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
			}
			if (name === "error" || name === "response.failed") return false;
			const raw = data.join("\n").trim();
			if (raw && raw !== "[DONE]" && !consume(raw, name)) return false;
		}
		return found;
	} catch {
		return false;
	}
}
