import { spawn } from "node:child_process";
import type { Model, Provider } from "./config.ts";
import { IS_OMP, readKey, truncateToWidth, type CommandContext } from "./host.ts";

import {
	authHeaders, authKind, buildTestRequest, hasOutput, hasVersion, parseModels, routeFor,
	type ListedModel, type MatchRow, type Route,
} from "./routing.ts";

export type ProbeKey = { mode: "stored" | "literal" | "none"; value?: string };
const TIMEOUT_MS = 15_000;

// OMP's resolver caches commands and cannot abort them. Keep each probe's process independent.
function runKeyCommand(command: string, signal: AbortSignal): Promise<string | undefined> {
	return new Promise((resolve) => {
		const detached = process.platform !== "win32";
		const child = spawn(command, {
			shell: true,
			detached,
			windowsHide: true,
			stdio: ["ignore", "pipe", "ignore"],
		});
		const stop = () => {
			// On POSIX kill the whole group, not just the shell waiting for the key helper.
			if (detached && child.pid) {
				try {
					process.kill(-child.pid, "SIGKILL");
					return;
				} catch {
					// Fall back to the direct child if the shell has no process group.
				}
			}
			child.kill("SIGKILL");
		};
		signal.addEventListener("abort", stop, { once: true });
		let output = "";
		child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
			if (output.length + chunk.length > 1024 * 1024) {
				child.stdout.destroy();
				stop();
				resolve(undefined);
				return;
			}
			output += chunk;
		});
		child.once("error", () => resolve(undefined));
		child.once("close", (code) => {
			signal.removeEventListener("abort", stop);
			resolve(code === 0 ? output.trim() || undefined : undefined);
		});
	});
}

function exactEnv(name: string): string | undefined {
	// Windows environment getters ignore case, but enumeration preserves it.
	return Object.keys(process.env).includes(name) ? process.env[name] : undefined;
}

async function resolveKey(ctx: CommandContext, { mode, value }: ProbeKey, signal: AbortSignal): Promise<string | undefined> {
	if (!value || mode === "none") return undefined;
	if (mode === "literal") return value;
	if (value === "dummy" || value === "ollama") return undefined;
	if (value.startsWith("!")) {
		const command = value.slice(1).trim();
		return command ? runKeyCommand(command, signal) : undefined;
	}
	if (!IS_OMP) return value.startsWith("$") ? process.env[value.slice(1)]?.trim() || undefined : value;

	const config = await import("@oh-my-pi/pi-coding-agent/config/resolve-config-value").catch(() => undefined);
	signal.throwIfAborted();
	if (value.startsWith("$") && !exactEnv(value) && exactEnv(value.slice(1))) {
		ctx.ui.notify(
			"OMP treats this key as literal. To use the environment variable, remove the $ prefix in the provider config.",
			"warning",
		);
	}
	return config?.resolveConfigValue ? config.resolveConfigValue(value) : exactEnv(value) || value;
}

class ProbeError extends Error {}

type Discovery = { models: ListedModel[]; listBase: string };

async function probeToken(ctx: CommandContext, key: ProbeKey, signal: AbortSignal) {
	const token = await resolveKey(ctx, key, signal);
	signal.throwIfAborted();
	if (!token && key.mode === "stored" && key.value && !["dummy", "ollama"].includes(key.value)) {
		throw new ProbeError("Could not resolve API key.");
	}
	return token;
}

function listBases({ api, baseUrl }: Route) {
	if (api === "google-generative-ai") return [baseUrl];
	if (api === "anthropic-messages") return [`${baseUrl}/v1`, baseUrl];
	const path = new URL(baseUrl).pathname;
	if (hasVersion(path)) return [baseUrl];
	const bases = [baseUrl, `${baseUrl}/v1`];
	if (path === "/") bases.push(`${baseUrl}/v1beta`);
	return bases;
}

async function requestModels(ctx: CommandContext, route: Route, key: ProbeKey, signal: AbortSignal): Promise<Discovery> {
	signal.throwIfAborted();
	const token = await probeToken(ctx, key, signal);
	let failure = "The endpoint returned no models.";
	for (const listBase of listBases(route)) {
		const first = listBase.endsWith("/v1beta") ? "google" : authKind(route.api);
		const alternate = first === "bearer" ? "anthropic" : "bearer";
		for (const kind of [first, alternate] as const) {
			signal.throwIfAborted();
			const headers = { accept: "application/json", "accept-encoding": "identity", ...authHeaders(kind, token) };
			const response = await fetch(`${listBase}/models`, { headers, signal, redirect: "error" });
			if (!response.ok) {
				void response.body?.cancel().catch(() => {});
				failure = `/models returned HTTP ${response.status}.`;
				if (response.status === 404 || response.status === 405) break;
				if (token && kind === first && (response.status === 401 || response.status === 403)) continue;
				throw new ProbeError(failure);
			}
			const body = await response.text();
			let json: unknown;
			try {
				json = JSON.parse(body);
			} catch {
				failure = "The /models response was not valid JSON.";
				break;
			}
			const models = parseModels(json);
			if (models.length) return { models, listBase };
			failure = "The endpoint returned no models.";
			break;
		}
	}
	throw new ProbeError(failure);
}

export async function probeModels(ctx: CommandContext, route: Route, key: ProbeKey): Promise<Discovery | null> {
	const normalized = routeFor(route.baseUrl, route.api);
	return runProbe(ctx, "Probing /models", TIMEOUT_MS, (signal) => requestModels(ctx, normalized, key, signal));
}

async function runProbe<T>(ctx: CommandContext, title: string, timeoutMs: number,
	work: (signal: AbortSignal, progress: (label: string) => void) => Promise<T>): Promise<T | null> {
	const result = await ctx.ui.custom<T | Error | null>((tui, theme, _kb, done) => {
		const controller = new AbortController();
		const { signal } = controller;
		const start = Date.now();
		const redraw = setInterval(() => tui.requestRender(), 100);
		const timeout = setTimeout(() => finish(new ProbeError(`${title} timed out.`)), timeoutMs);
		let label = title;
		// Mount the dialog before starting a request or a stored key command.
		const launch = setTimeout(() => {
			void work(signal, (value) => { label = value; tui.requestRender(); }).then(finish, (error) => {
				finish(error instanceof ProbeError ? error : new Error("Request failed"));
			});
		}, 0);

		function dispose() {
			clearTimeout(launch);
			clearTimeout(timeout);
			clearInterval(redraw);
			controller.abort();
		}

		function finish(value: T | Error | null) {
			if (signal.aborted) return;
			dispose();
			done(value);
		}

		return {
			render(width: number) {
				const elapsed = Date.now() - start;
				const frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";
				const spinner = frames[Math.floor(elapsed / 100) % frames.length];
				const status = theme.fg("accent", `${spinner} ${label}`);
				const hint = theme.fg("dim", `Esc cancel · ${Math.floor(elapsed / 1000)}s`);
				const line = ` ${status}  ${hint}`;
				return [truncateToWidth(line, Math.max(1, width))];
			},
			handleInput(data: string) {
				const { id } = readKey(data);
				if (id === "escape" || id === "ctrl+c") finish(null);
			},
			invalidate() {},
			dispose,
		};
	});
	if (result instanceof Error) throw result;
	return result ?? null;
}

async function readOutput(response: Response): Promise<string> {
	const reader = response.body?.getReader();
	if (!reader) return "";
	const decoder = new TextDecoder();
	let body = "";
	let size = 0;
	while (true) {
		const { done, value } = await reader.read();
		if (done) return body + decoder.decode();
		size += value.byteLength;
		if (size > 1024 * 1024) {
			void reader.cancel().catch(() => {});
			throw new ProbeError("Response too large");
		}
		body += decoder.decode(value, { stream: true });
	}
}

// The batch only has one provider credential. Never replay it on another origin
// or approximate a custom authentication setup with a different set of headers.
export function canTest(provider: Provider, model: Model | undefined, routes: Route[]): boolean {
	for (const config of [provider, model]) {
		if (!config) continue;
		if (config.headers && Object.keys(config.headers).length) return false;
		if (config.authHeader || (config.auth != null && config.auth !== "apiKey")) return false;
	}
	if (!provider.baseUrl || (provider.apiKey != null && typeof provider.apiKey !== "string") || (model && "apiKey" in model)) return false;
	try {
		const origin = new URL(routeFor(provider.baseUrl, "openai-completions").baseUrl).origin;
		if (model?.baseUrl != null && new URL(routeFor(model.baseUrl, "openai-completions").baseUrl).origin !== origin) return false;
		return routes.every((route) => new URL(route.baseUrl).origin === origin);
	} catch {
		return false;
	}
}

export function testCandidates(row: MatchRow): Route[] {
	if (row.blocked) return [];
	return row.manual ? [row.chosen] : row.routes;
}

// Only the first usable response wins. A terminal failure stops the entire batch.
async function testModel(row: MatchRow, token: string | undefined, signal: AbortSignal, progress: (api: string) => void) {
	const denied = new Set<string>();
	row.state = "failed";
	row.include = false;
	for (const route of testCandidates(row)) {
		const kind = token ? authKind(route.api) : "none";
		if (denied.has(kind)) continue;
		signal.throwIfAborted();
		progress(route.api);
		const { url, init } = buildTestRequest(route, row.model.id, token);
		const res = await fetch(url, { ...init, signal });
		if (!res.ok) {
			void res.body?.cancel().catch(() => {});
			row.reason = `HTTP ${res.status}`;
			if (res.status === 401 || res.status === 403) denied.add(kind);
			else if (![400, 404, 405, 415, 422].includes(res.status)) return "stop";
			continue;
		}
		const sse = /^text\/event-stream\b/i.test(res.headers.get("content-type") ?? "");
		if (!hasOutput(route.api, await readOutput(res), sse)) {
			row.reason = "No usable output";
			continue;
		}
		row.chosen = route;
		row.include = true;
		row.state = "tested";
		row.reason = "Minimal prompt succeeded";
		break;
	}
	return "continue";
}

export function testRoutes(ctx: CommandContext, rows: MatchRow[], key: ProbeKey): Promise<MatchRow[] | null> {
	const selected = rows.filter((row) => row.include).map((row) => ({ ...row }));
	return runProbe(ctx, "Testing models", TIMEOUT_MS * (selected.length + 1), async (signal, progress) => {
		const token = await probeToken(ctx, key, signal);
		let stopped = false;
		for (const [i, row] of selected.entries()) {
			signal.throwIfAborted();
			if (row.blocked || stopped) {
				row.state = "skipped";
				row.reason = row.blocked ? "custom endpoint or auth" : "Batch stopped";
				row.include = false;
				continue;
			}
			const deadline = AbortSignal.timeout(TIMEOUT_MS);
			const id = row.model.id.replace(/[\x00-\x1f\x7f-\x9f]/g, "�");
			try {
				stopped = await testModel(row, token, AbortSignal.any([signal, deadline]), (api) => {
					progress(`Testing ${i + 1}/${selected.length} · ${id} · ${api}`);
				}) === "stop";
			} catch (error) {
				signal.throwIfAborted();
				row.reason = deadline.aborted ? "Timed out" : error instanceof ProbeError ? error.message : "Request failed";
				stopped = true;
			}
		}
		return selected;
	});
}
