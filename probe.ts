import { spawn } from "node:child_process";
import type { Model, Provider } from "./config.ts";
import { fieldNames, mergeMetadata, optionsFor, type HeaderDraft, type HeaderProfile } from "./headers.ts";
import { IS_OMP, readKey, truncateToWidth, type CommandContext } from "./host.ts";
import {
	candidatesFor, discoverModels, listBases, RequestError, testModelRow, type Discovery,
} from "./request.ts";
import { routeFor, type MatchRow, type Route } from "./routing.ts";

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

async function probeToken(ctx: CommandContext, key: ProbeKey, signal: AbortSignal) {
	const token = await resolveKey(ctx, key, signal);
	signal.throwIfAborted();
	if (!token && key.mode === "stored" && key.value && !["dummy", "ollama"].includes(key.value)) {
		throw new ProbeError("Could not resolve API key.");
	}
	return token;
}

async function requestModels(ctx: CommandContext, route: Route, key: ProbeKey, signal: AbortSignal, profiles: HeaderProfile[]): Promise<Discovery> {
	signal.throwIfAborted();
	const token = await probeToken(ctx, key, signal);
	return discoverModels({ route, token, profiles, signal });
}

export async function probeModels(ctx: CommandContext, route: Route, key: ProbeKey, draft: HeaderDraft, provider: Provider): Promise<Discovery | null> {
	const normalized = routeFor(route.baseUrl, route.api);
	const profiles = optionsFor(draft, "discovery", mergeMetadata(provider.headers));
	if (profiles.some((p) => Object.keys(p.headers).length)) {
		const max = Math.min(6, listBases(normalized).length * profiles.length * (key.mode === "none" ? 1 : 2));
		const details = `${new URL(normalized.baseUrl).origin} · up to ${max} GET requests\nMetadata: ${fieldNames(profiles)}`;
		if (!(await ctx.ui.confirm("Discover with headers?", details))) return null;
	}
	return runProbe(ctx, "Probing /models", TIMEOUT_MS, (signal) => requestModels(ctx, normalized, key, signal, profiles));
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
				finish(error instanceof ProbeError ? error : error instanceof RequestError ? new ProbeError(error.message) : new Error("Request failed"));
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

// The batch only has one provider credential. Never replay it on another origin
// or approximate a custom authentication setup with a different set of headers.
export function canTest(provider: Provider, model: Model | undefined, routes: Route[]): boolean {
	for (const config of [provider, model]) {
		if (!config) continue;

		if (config.authHeader || (config.auth != null && config.auth !== "apiKey")) return false;
	}
	if (!provider.baseUrl || (provider.apiKey != null && typeof provider.apiKey !== "string") || (model && "apiKey" in model)) return false;
	try {
		mergeMetadata(provider.headers, model?.headers);
		const origin = new URL(routeFor(provider.baseUrl, "openai-completions").baseUrl).origin;
		if (model?.baseUrl != null && new URL(routeFor(model.baseUrl, "openai-completions").baseUrl).origin !== origin) return false;
		return routes.every((route) => new URL(route.baseUrl).origin === origin);
	} catch {
		return false;
	}
}

export function testCandidates(row: MatchRow) {
	return candidatesFor(row);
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
				stopped = await testModelRow(row, token, {
					signal: AbortSignal.any([signal, deadline]),
					host: IS_OMP ? "omp" : "pi",
					progress: (label) => progress(`Testing ${i + 1}/${selected.length} · ${id} · ${label}`),
				}) === "stop";
			} catch (error) {
				signal.throwIfAborted();
				row.reason = deadline.aborted ? "Timed out" : error instanceof ProbeError || error instanceof RequestError ? error.message : "Request failed";
				stopped = true;
			}
		}
		return selected;
	});
}
