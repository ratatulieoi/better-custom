import type { Route } from "./routing.ts";

export type Metadata = Record<string, string>;
export type HeaderProfile = {
	id: string;
	label: string;
	scope: "discovery" | "inference" | "both";
	headers: Metadata;
};
export type HeaderDraft = { profiles: HeaderProfile[]; lock?: string; inferenceLock?: string; nextId?: number };
export const standard: HeaderProfile = { id: "default", label: "Default", scope: "both", headers: {} };

// Only literal, non-secret metadata can be replayed by both host adapters.
export function mergeMetadata(...sources: (Metadata | undefined)[]): Metadata {
	const result: Metadata = {};
	for (const source of sources) {
		if (source === undefined) continue;
		if (!source || typeof source !== "object" || Array.isArray(source)) throw new Error("Expected a JSON object.");
		for (const [raw, value] of Object.entries(source)) {
			const name = raw.toLowerCase();
			if (!/^(?:x-[a-z0-9-]+|http-referer|openai-organization|openai-project)$/.test(name) ||
				/auth|cookie|token|secret|key|session|proxy|forward|host|signature|credential|password|real-ip|rewrite|original|method-override|^x-(?:goog|anthropic|stainless)-/.test(name) ||
				typeof value !== "string" || !/^[\x20-\x7e]+$/.test(value) || value.trim() !== value || /^[!$]/.test(value)) {
				throw new Error("Unsupported by this host. Use literal, non-secret metadata only.");
			}
			if (Object.hasOwn(result, name) && result[name] !== value) throw new Error("Conflicting header values. Unsupported by this host.");
			result[name] = value;
		}
	}
	return result;
}

export type Scope = "discovery" | "inference";

export function scoped(draft: HeaderDraft, scope: Scope) {
	const profiles = draft.profiles.filter((p) => p.scope === scope || p.scope === "both");
	const lock = scope === "inference" ? draft.inferenceLock ?? draft.lock : draft.lock;
	return { profiles, locked: [standard, ...profiles].find((p) => p.id === lock) };
}

export function removeProfiles(draft: HeaderDraft, inferenceOnly: boolean, id?: string): HeaderDraft {
	const profiles: HeaderProfile[] = [];
	for (const p of draft.profiles) {
		if ((id && p.id !== id) || (inferenceOnly && p.scope === "discovery")) profiles.push(p);
		else if (inferenceOnly && p.scope === "both") profiles.push({ ...p, scope: "discovery" });
	}
	const keep = (lock?: string) => lock === "default" || profiles.some((p) => p.id === lock) ? lock : undefined;
	if (!id) return { ...draft, profiles, lock: inferenceOnly ? keep(draft.lock) : undefined,
		inferenceLock: inferenceOnly ? "auto" : undefined };
	// Removing a POST lock must not silently inherit a different GET lock.
	const inferenceLock = draft.inferenceLock === id ? "auto" : draft.inferenceLock;
	return { ...draft, profiles, lock: keep(draft.lock), inferenceLock };
}

export function optionsFor(draft: HeaderDraft, scope: Scope, saved: Metadata = {}, listed?: HeaderProfile) {
	const { profiles: applicable, locked } = scoped(draft, scope);
	const choices = locked ? [locked] : [standard, ...applicable];
	const normalized = mergeMetadata(saved);
	const seen = new Set<string>();
	const options: HeaderProfile[] = [];
	for (const profile of choices) {
		const extra = mergeMetadata(profile.headers);
		if (Object.entries(extra).some(([k, v]) => Object.hasOwn(normalized, k) && normalized[k] !== v)) {
			if (locked) throw new Error("Conflicting locked profile.");
			continue;
		}
		const headers = { ...normalized, ...extra };
		const signature = JSON.stringify(headers, Object.keys(headers).sort());
		if (seen.has(signature)) continue;
		seen.add(signature);
		if (listed?.scope === "both" && profile.scope === "both" && listed.id === profile.id && profile.id !== standard.id) {
			options.unshift({ ...profile, headers });
		} else options.push({ ...profile, headers });
		if (options.length === 3) break;
	}
	return options;
}

export function attempts(routes: Route[], profiles: HeaderProfile[]) {
	const queue: { route: Route; profile: HeaderProfile }[] = [];
	if (!profiles.length) return queue;
	for (let round = 0; round < profiles.length; round++) {
		for (const [index, route] of routes.entries()) {
			if (queue.length === 8) return queue;
			const slot = round === 0 ? 0 : 1 + (index + round - 1) % (profiles.length - 1);
			queue.push({ route, profile: profiles[slot] });
		}
	}
	return queue;
}

export function fieldNames(profiles: HeaderProfile[]) {
	return [...new Set(profiles.flatMap((p) => Object.keys(p.headers)))].join(", ") || "none";
}
