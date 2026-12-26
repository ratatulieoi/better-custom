import * as CodingAgent from "@mariozechner/pi-coding-agent";
import type { ExtensionCommandContext } from "@mariozechner/pi-coding-agent";

export type CommandContext = ExtensionCommandContext;
export const IS_OMP = "logger" in CodingAgent;
export const AGENT_DIR = CodingAgent.getAgentDir();

type PickerKey = { id?: string; text?: string };
export let readKey: (data: string) => PickerKey;
export let truncateToWidth: (text: string, width: number, ellipsis?: "") => string;
export let visibleWidth: (text: string) => number;

function plainInput(data: string): string | undefined {
	const text = data.replace(/^\x1b\[200~|\x1b\[201~$/g, "");
	return /[\x00-\x1f\x7f-\x9f]/.test(text) ? undefined : text;
}

// Pi added max after xhigh. Check the running host, not the model being
// edited: its missing max mapping is precisely what the user may want to add.
export async function supportsMaxReasoning(): Promise<boolean> {
	if (IS_OMP) return true;
	const piAiPackage = "@mariozechner/pi-ai";
	const { getSupportedThinkingLevels } = await import(piAiPackage);
	const levels = getSupportedThinkingLevels?.({ reasoning: true, thinkingLevelMap: { max: "max" } });
	return levels?.includes("max") ?? false;
}

export async function initHost() {
	// OMP replaced its TUI in 19.2. Earlier versions use the same API as Pi.
	if (IS_OMP && !/^19\.[01]\./.test(CodingAgent.VERSION)) {
		const width = await import("@oh-my-pi/pi-tui/text/width");
		const { decodeKey } = await import("@oh-my-pi/pi-tui/driver/input/keys");
		truncateToWidth = width.truncate;
		visibleWidth = width.visibleWidth;
		readKey = (data) => {
			const key = decodeKey(data, { kitty: false, backspaceIsCtrl: false });
			if (key?.kind === "release") return {};
			return { id: key?.id, text: key?.text ?? plainInput(data) };
		};
		return;
	}

	// Modern OMP rejects literal upstream TUI imports even in unreachable code.
	const piTuiPackage = "@mariozechner/pi-tui";
	const tui = IS_OMP ? await import("@oh-my-pi/pi-tui") : await import(piTuiPackage);
	truncateToWidth = tui.truncateToWidth;
	visibleWidth = tui.visibleWidth;
	const printable = tui.decodePrintableKey ?? tui.decodeKittyPrintable;
	readKey = (data) => {
		if (tui.isKeyRelease(data)) return {};
		return { id: tui.parseKey(data), text: printable(data) ?? plainInput(data) };
	};
}

// input() takes a placeholder, not an editable value. Both hosts support a
// prefilled editor; OMP needs promptStyle for Enter to submit instead of newline.
export function editText(ctx: CommandContext, title: string, value = "") {
	if (!IS_OMP) return ctx.ui.editor(title, value);
	const ui = ctx.ui as {
		editor(title: string, value: string, opts: undefined, editor: { promptStyle: boolean }): Promise<string | undefined>;
	};
	return ui.editor(title, value, undefined, { promptStyle: true });
}

export function inputKey(ctx: CommandContext, title: string) {
	if (!IS_OMP) return ctx.ui.input(title);
	const ui = ctx.ui as {
		input(title: string, placeholder: string, opts: { secret: boolean }): Promise<string | undefined>;
	};
	return ui.input(title, "", { secret: true });
}
