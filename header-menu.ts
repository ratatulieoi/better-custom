import { editText, type CommandContext } from "./host.ts";
import { fieldNames, mergeMetadata, removeProfiles, scoped, standard, type HeaderDraft, type HeaderProfile } from "./headers.ts";
import { menu } from "./picker.ts";

export function profileLabel(draft: HeaderDraft, inferenceOnly = false) {
	const label = (scope: "discovery" | "inference") => {
		const { profiles, locked } = scoped(draft, scope);
		return locked?.label ?? `Auto Match (${1 + profiles.length})`;
	};
	return inferenceOnly ? `POST ${label("inference")}` : `GET ${label("discovery")} · POST ${label("inference")}`;
}

export async function editProfiles(ctx: CommandContext, draft: HeaderDraft, inferenceOnly = false): Promise<HeaderDraft | null> {
	const choices = [standard, ...draft.profiles].filter((p) => !inferenceOnly || p.scope !== "discovery");
	const choice = await menu(ctx, `Headers… · ${profileLabel(draft, inferenceOnly)}`, [
		{ value: "auto", label: "Auto Match", detail: "Current headers first, then approved metadata profiles" },
		...choices.map((p) => ({ value: p.id, label: p.label, detail: `${p.scope} · ${fieldNames([p])}` })),
		{ value: "add", label: "Add profile", detail: "Non-secret metadata only · saved as plain text on Apply" },
		...(choices.length > 1 ? [{ value: "remove", label: "Remove one profile" }] : []),
		{ value: "clear", label: inferenceOnly ? "Clear inference profiles" : "Clear draft profiles", detail: "Keep all stored headers" },
	]);
	if (!choice) return null;
	if (choice === "clear") return removeProfiles(draft, inferenceOnly);
	if (choice === "remove") {
		const id = await menu(ctx, "Remove profile", choices.slice(1).map((p) => ({ value: p.id, label: p.label })));
		return id ? removeProfiles(draft, inferenceOnly, id) : null;
	}
	if (choice !== "add") return inferenceOnly ? { ...draft, inferenceLock: choice }
		: { ...draft, lock: choice === "auto" ? undefined : choice, inferenceLock: undefined };
	const kind = await menu(ctx, "Add metadata profile", [
		{ value: "X-Project-Id", label: "Project · X-Project-Id" },
		{ value: "X-Client-Name", label: "Client · X-Client-Name" },
		{ value: "OpenAI-Project", label: "OpenAI · OpenAI-Project" },
		{ value: "json", label: "Custom JSON" },
	]);
	if (!kind) return null;
	const scope = inferenceOnly ? "inference" : await menu(ctx, "Send metadata for", [
		{ value: "discovery", label: "Discovery only" },
		{ value: "inference", label: "Inference only" },
		{ value: "both", label: "Both" },
	]);
	if (scope !== "discovery" && scope !== "inference" && scope !== "both") return null;
	if ((scope !== "discovery" && scoped(draft, "inference").profiles.length >= 2) ||
		(scope !== "inference" && scoped(draft, "discovery").profiles.length >= 2)) {
		ctx.ui.notify("Maximum two named profiles per scope. Remove a profile first.", "warning");
		return null;
	}
	const raw = await editText(ctx, `${kind} · literal non-secret metadata only`);
	if (!raw?.trim()) return null;
	try {
		const headers = mergeMetadata(kind === "json" ? JSON.parse(raw) : { [kind]: raw });
		if (!Object.keys(headers).length) throw new Error();
		const id = String(draft.nextId ?? (draft.profiles.length + 1));
		const profile: HeaderProfile = { id, label: `${kind} #${id}`, scope, headers };
		return { ...draft, nextId: Number(id) + 1, profiles: [...draft.profiles, profile] };
	} catch {
		ctx.ui.notify("Invalid or unsupported metadata. Use non-conflicting literal string fields only.", "warning");
		return null;
	}
}
