import { readKey, truncateToWidth, visibleWidth, type CommandContext } from "./host.ts";

export type Item = {
	value: string;
	label: string;
	suffix?: string;
	detail?: string;
	searchText?: string;
	owner?: string;
	danger?: boolean;
};

// Only navigation state survives a trip to another screen. Rows come from the current config.
export type Position = { query?: string; cursor?: number; focus?: string };
type Mode = "providers" | "models" | "actions" | "probe" | "menu";
type Options<T> = {
	mode?: Mode;
	position?: Position;
	selected?: Set<string>;
	searchRows?: () => T[];
	empty?: string;
	canProbe?: boolean;
	confirm?: string;
};
type Choice<T> = { action: "open"; item: T } | { action: "add" | "probe" | "actions"; item?: T };

// Keep literal ID matches ahead of abbreviations. Only match metadata literally:
// matching scattered letters in a URL or description makes bulk selection surprising.
function score(item: Item, query: string): number {
	const label = item.label.toLowerCase();
	if (label === query) return 0;
	if (label.startsWith(query)) return 1;
	const at = label.indexOf(query);
	if (at !== -1) return 2 + at / label.length;
	const metadata = item.searchText ?? `${item.suffix ?? ""} ${item.detail ?? ""}`;
	if (metadata.toLowerCase().includes(query)) return 3;
	let first = -1;
	let end = 0;
	for (const c of query) {
		const index = label.indexOf(c, end);
		if (index < 0) return Infinity;
		if (first === -1) first = index;
		end = index + c.length;
	}
	return 4 + (end - first - query.length) + first / label.length;
}

function matches<T extends Item>(items: T[], query: string, searchRows?: () => T[]): T[] {
	const term = query.trim().toLowerCase();
	if (!term) return items;
	const rows = searchRows ? items.concat(searchRows()) : items;
	return rows.map((item) => ({ item, rank: score(item, term) }))
		.filter(({ rank }) => Number.isFinite(rank))
		.sort((a, b) => a.rank - b.rank)
		.map(({ item }) => item);
}

// Version tags often distinguish otherwise identical long model IDs.
function compactLabel(label: string, width: number) {
	if (width < 12 || visibleWidth(label) <= width) return truncateToWidth(label, width);
	const tail = Array.from(label).slice(-Math.min(12, Math.floor(width / 4))).join("");
	return truncateToWidth(label, Math.max(1, width - visibleWidth(tail) - 1), "") + "…" + tail;
}

function plain(text: string) {
	return text.replace(/[\x00-\x1f\x7f-\x9f]/g, "�");
}

// Choose complete hints, not a clipped prefix of the longest version.
function hintLines(width: number, mode: Mode, confirm: string, marked: number, canProbe: boolean, empty: boolean) {
	const fit = (...lines: string[]) => lines.find((line) => visibleWidth(line) < width) ?? lines.at(-1)!;
	const back = mode === "providers" ? "close" : "back";
	const enter = empty ? "Ctrl+U clear" : mode === "probe" && !marked ? "Mark to add" : `Enter ${confirm}`;
	const second = fit(
		`${enter}  Esc ${back}  ↑↓ move  PgUp/Dn  Home/End  ? shortcuts`,
		`${enter}  Esc ${back}  ↑↓ move  ? keys`,
		`${enter}  Esc ${back}  ? keys`,
		`${enter}  Esc ${back}  ?`,
		"Enter  Esc  ? keys", "↵  Esc  ?",
	);
	if (mode === "models" || mode === "probe") {
		const actions = mode === "models" ? "  Tab actions" : "";
		const clear = marked ? "  Ctrl+X unmark all" : "";
		const extra = mode === "models" ? `  Ctrl+N add${canProbe ? "  F5 probe" : ""}` : "";
		const mark = "Space mark  Ctrl+A matches";
		return [fit(mark + actions + clear + extra, mark + actions + clear, mark + actions,
			mode === "models" ? "Space mark  Ctrl+A all  Tab menu" : mark,
			"Space mark  Ctrl+A all", "Space  ^A all"), second];
	}
	if (mode === "providers") return [fit(
		"Tab provider actions  Ctrl+N add provider  Ctrl+U clear search",
		"Tab actions  Ctrl+N add  Ctrl+U clear", "Tab actions  Ctrl+N add", "Tab menu  ^N add",
	), second];
	return [fit("Backspace delete  Ctrl+U clear search", "Ctrl+U clear search", "↑↓ move"), second];
}

function help(mode: Mode, canProbe: boolean) {
	const lines = [
		"↑ ↓       Move, wrap at ends", "PgUp/Dn   Move one page", "Home/End  First / last match",
		"Type      Filter results", "Ctrl+U    Clear search", "Enter / → Open or confirm", "Esc / ←   Back",
	];
	if (mode === "providers") lines.push("Ctrl+N    Add provider");
	if (mode === "providers" || mode === "models") lines.push("Tab       Provider actions");
	if (mode === "models" || mode === "actions") {
		lines.push("Ctrl+N    Add models by ID");
		if (canProbe) lines.push("F5        Probe for models");
	}
	if (mode === "models" || mode === "probe") {
		lines.push("Space     Toggle one mark", "Ctrl+A    Toggle all matches", "Ctrl+X    Clear all marks");
	}
	return lines;
}

export async function pick<T extends Item>(
	ctx: CommandContext, title: string, items: T[], options: Options<T> = {},
): Promise<Choice<T> | null> {
	const { mode = "menu", position = {}, selected, searchRows, canProbe = false } = options;
	return ctx.ui.custom<Choice<T> | null>((tui, theme, _kb, done) => {
		let query = position.query ?? "";
		let cursor = position.cursor ?? 0;
		let pageSize = 10;
		let showingHelp = false;
		let helpStart = 0;
		const shortcuts = help(mode, canProbe);
		if (position.focus !== undefined) {
			const index = matches(items, query, searchRows).findIndex((row) => row.value === position.focus);
			if (index >= 0) cursor = index;
		}

		function close(choice: Choice<T> | null, current?: T) {
			Object.assign(position, { query, cursor, focus: current?.value });
			done(choice);
		}

		function setQuery(text: string) {
			query = text;
			cursor = 0;
			tui.requestRender();
		}

		return {
			// Pi fullscreen otherwise routes Page Up/Down to the transcript.
			capturesViewportInput: true,
			invalidate() {},
			render(width: number) {
				const host = tui as { size?(): { rows: number }; terminal?: { rows: number } };
				const height = host.size?.().rows ?? host.terminal?.rows ?? process.stdout.rows ?? 24;
				const w = Math.max(1, width);
				const lines: string[] = [];
				const add = (line: string) => lines.push(truncateToWidth(line, w));
				const dim = (text: string) => theme.fg("dim", text);
				const accent = (text: string) => theme.fg("accent", text);
				const border = dim("─".repeat(w));
				const header = (label: string, status: string) => {
					const space = Math.max(1, w - visibleWidth(status) - 4);
					const name = compactLabel(plain(label), space);
					add(` ${accent(theme.bold(name))}${" ".repeat(space - visibleWidth(name) + 2)}${dim(status)}`);
				};
				if (showingHelp) {
					pageSize = Math.max(1, height - 8);
					helpStart = Math.max(0, Math.min(helpStart, shortcuts.length - pageSize));
					header("Shortcuts", "? / Esc back");
					for (const line of shortcuts.slice(helpStart, helpStart + pageSize)) add(` ${line}`);
					if (pageSize < shortcuts.length) add(dim(" ↑↓ scroll"));
					return lines;
				}

				const rows = matches(items, query, searchRows);
				cursor = Math.max(0, Math.min(cursor, rows.length - 1));
				const current = rows[cursor];
				const count = selected?.size ?? 0;
				const hidden = selected && count && query ? count - rows.reduce((n, r) => n + Number(selected.has(r.value)), 0) : 0;
				const marks = count ? `${count} marked${hidden ? ` (${hidden} hidden)` : ""}` : "";
				const index = `${current ? cursor + 1 : 0}/${rows.length}`;
				const status = marks ? (w < 44 ? marks : `${marks}  ${index}`) : index;
				const spacious = height >= 19;
				if (spacious) add(border);
				header(title, status);
				const placeholder = mode === "providers" ? "Find a provider or model" : "Type to filter";
				const search = query ? theme.fg("text", compactLabel(plain(query), Math.max(1, w - 3))) : dim(placeholder);
				const clear = query && current && visibleWidth(search) + 20 < w ? dim("  · Ctrl+U clear") : "";
				add(` ${accent("/")} ${search}${clear}`);
				pageSize = Math.max(1, Math.min(16, height - (spacious ? 12 : 9)));
				const start = Math.max(0, Math.min(cursor - Math.floor(pageSize / 2), rows.length - pageSize));
				if (!current) add(theme.fg("warning", query ? " No matches. Ctrl+U clears." : ` ${options.empty ?? "No items."}`));
				for (let i = start; i < Math.min(start + pageSize, rows.length); i++) {
					const item = rows[i];
					const active = i === cursor;
					const box = !selected ? "" : selected.has(item.value) ? theme.fg("success", "[x] ") : dim("[ ] ");
					const owner = item.owner ? "  in " + compactLabel(plain(item.owner), Math.max(1, Math.floor(w / 3))) : "";
					const room = Math.max(1, w - (selected ? 6 : 2) - visibleWidth(owner));
					const name = compactLabel(plain(item.label), room);
					const label = theme.fg(item.danger ? "error" : active ? "accent" : "text", name);
					const remaining = room - visibleWidth(name);
					const suffix = owner || (item.suffix && remaining >= 6 ? truncateToWidth("  " + plain(item.suffix), remaining) : "");
					add(`${active ? accent("› ") : "  "}${box}${active ? theme.bold(label) : label}${dim(suffix)}`);
				}
				if (spacious && current?.detail) add(theme.fg("muted", `  ${plain(current.detail)}`));
				if (spacious) add(border);
				const confirm = count ? `${mode === "probe" ? "add" : "edit"} ${count}` : options.confirm ?? "open";
				for (const line of hintLines(w, mode, confirm, count, canProbe, !current && !!query)) {
					const hints = line.split("  ").map((hint) => {
						const [key, ...rest] = hint.split(" ");
						return theme.fg("muted", key) + (rest.length ? dim(` ${rest.join(" ")}`) : "");
					});
					add(` ${hints.join("  ")}`);
				}
				return lines;
			},
			handleInput(data: string) {
				const { id, text } = readKey(data);
				const back = id === "escape" || id === "left" || id === "ctrl+c";
				if (showingHelp || text === "?" || id === "f1") {
					if (!showingHelp) { showingHelp = true; helpStart = 0; }
					else if (back || text === "?" || id === "f1" || id === "enter") showingHelp = false;
					else if (id === "down" || id === "pageDown") helpStart += id === "down" ? 1 : pageSize;
					else if (id === "up" || id === "pageUp") helpStart -= id === "up" ? 1 : pageSize;
					tui.requestRender();
					return;
				}
				if (id === "ctrl+u") return setQuery("");
				if (id === "backspace" && query) return setQuery(Array.from(query).slice(0, -1).join(""));
				if (text && !(selected && id === "space") && !back) return setQuery(query + text);
				const rows = matches(items, query, searchRows);
				const last = rows.length - 1;
				const current = rows[cursor];
				if (back) return close(null, current);
				if (id === "ctrl+n" && (mode === "models" || mode === "providers" || mode === "actions")) {
					return close({ action: "add" }, current);
				}
				if (id === "f5" && canProbe) return close({ action: "probe" }, current);
				if (id === "tab" && (mode === "models" || (mode === "providers" && current))) {
					return close({ action: "actions", item: current }, current);
				}
				if (id === "ctrl+x" && selected) {
					selected.clear();
				} else if (!current) return;
				else if (id === "up") cursor = cursor > 0 ? cursor - 1 : last;
				else if (id === "down") cursor = cursor < last ? cursor + 1 : 0;
				else if (id === "pageUp") cursor = Math.max(0, cursor - pageSize);
				else if (id === "pageDown") cursor = Math.min(last, cursor + pageSize);
				else if (id === "home") cursor = 0;
				else if (id === "end") cursor = last;
				else if (id === "space" && selected) {
					if (selected.has(current.value)) selected.delete(current.value);
					else selected.add(current.value);
				} else if (id === "ctrl+a" && selected) {
					const mark = rows.some((row) => !selected.has(row.value));
					for (const row of rows) {
						if (mark) selected.add(row.value);
						else selected.delete(row.value);
					}
				} else if (id === "enter" || id === "right") {
					if (mode === "probe" && !selected?.size) return;
					return close({ action: "open", item: current }, current);
				} else return;
				tui.requestRender();
			},
		};
	});
}

export async function menu(ctx: CommandContext, title: string, items: Item[], position?: Position) {
	const choice = await pick(ctx, title, items, { position, confirm: "choose" });
	return choice?.item?.value ?? null;
}
