import { spawn } from "node:child_process";
import { IS_OMP, readKey, truncateToWidth, type CommandContext } from "./host.ts";

type ProbeKey = { mode: "stored" | "literal" | "none"; value?: string };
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

async function requestModels(
	ctx: CommandContext,
	baseUrl: string,
	key: ProbeKey,
	signal: AbortSignal,
): Promise<string[] | Error> {
	signal.throwIfAborted();
	const url = new URL("models", baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`);
	const token = await resolveKey(ctx, key, signal);
	signal.throwIfAborted();
	const headers: Record<string, string> = { accept: "application/json", "accept-encoding": "identity" };
	if (token) headers.authorization = `Bearer ${token}`;
	const response = await fetch(url.href, { headers, signal });
	signal.throwIfAborted();
	// Error bodies, status text and fetch errors can include credentials.
	if (!response.ok) return new Error(`/models returned HTTP ${response.status}.`);
	const json: unknown = await response.json().catch(() => undefined);
	signal.throwIfAborted();
	if (json === undefined) return new Error("The /models response was not valid JSON.");
	const models = Array.isArray(json) ? json : (json as { data?: unknown } | null)?.data;
	const ids = new Set<string>();
	if (Array.isArray(models)) {
		for (const model of models) {
			const id = typeof model?.id === "string" ? model.id.trim() : "";
			if (id && !/[\x00-\x1f\x7f-\x9f]/.test(id)) ids.add(id);
		}
	}
	return [...ids].sort((a, b) => a.localeCompare(b));
}

export async function probeModels(ctx: CommandContext, baseUrl: string, key: ProbeKey): Promise<string[] | null> {
	const result = await ctx.ui.custom<string[] | Error | null>((tui, theme, _kb, done) => {
		const controller = new AbortController();
		const { signal } = controller;
		const start = Date.now();
		const redraw = setInterval(() => tui.requestRender(), 100);
		const timeout = setTimeout(() => finish(new Error("Probing /models timed out after 15 seconds.")), TIMEOUT_MS);
		// Let the dialog mount before starting a request or a stored key command.
		const launch = setTimeout(() => {
			void requestModels(ctx, baseUrl, key, signal).then(finish, () => {
				finish(new Error("Could not reach /models. Check the provider URL."));
			});
		}, 0);

		function dispose() {
			clearTimeout(launch);
			clearTimeout(timeout);
			clearInterval(redraw);
			controller.abort();
		}

		function finish(value: string[] | Error | null) {
			if (signal.aborted) return;
			dispose();
			done(value);
		}

		return {
			render(width: number) {
				const elapsed = Date.now() - start;
				const frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";
				const spinner = frames[Math.floor(elapsed / 100) % frames.length];
				const status = theme.fg("accent", `${spinner} Probing /models`);
				const hint = theme.fg("dim", `Esc cancel · ${Math.floor(elapsed / 1000)}s`);
				const line = width < 38 ? ` ${spinner} /models  Esc cancel` : ` ${status}  ${hint}`;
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
