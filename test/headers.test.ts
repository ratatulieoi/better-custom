import test from "node:test";
import assert from "node:assert/strict";
import { attempts, fieldNames, mergeMetadata, optionsFor, removeProfiles, scoped, type HeaderProfile } from "../headers.ts";
import { rankRoutes, routeFor } from "../routing.ts";

const project: HeaderProfile = { id: "1", label: "Project", scope: "discovery", headers: { "X-Project-Id": "project" } };
const client: HeaderProfile = { id: "2", label: "Client", scope: "inference", headers: { "X-Client-Name": "alpha" } };
const draft = { profiles: [project, client] };

test("scope isolates model metadata from discovery and honors explicit locks", () => {
	assert.deepEqual(optionsFor(draft, "discovery").map((p) => p.headers), [{}, { "x-project-id": "project" }]);
	assert.deepEqual(optionsFor(draft, "inference").map((p) => p.headers), [{}, { "x-client-name": "alpha" }]);
	assert.deepEqual(optionsFor({ ...draft, lock: "2" }, "inference").map((p) => p.id), ["2"]);
	assert.equal(fieldNames(optionsFor(draft, "inference")), "x-client-name");
});

test("case-insensitive merge never overwrites stored metadata or mutates aliases", () => {
	const saved = Object.freeze({ "X-Client-Name": "alpha" });
	assert.deepEqual(mergeMetadata(saved, { "x-title": "app" }), { "x-client-name": "alpha", "x-title": "app" });
	assert.throws(() => mergeMetadata(saved, { "x-client-name": "beta" }), /Conflicting/);
	assert.equal(optionsFor(draft, "inference", saved).length, 1);
});

test("rejects transport, authentication, dynamic and malformed metadata", () => {
	for (const name of ["Authorization", "Cookie", "Host", "X-Api-Key", "x-forwarded-for", "X-Access-Token", "x-goog-api-key", "Content-Length", "User-Agent", "X-Field\n", "__proto__"]) {
		assert.throws(() => mergeMetadata({ [name]: "invalid" }));
	}
	for (const value of ["!command", "$SECRET", " foo", "abc\r\nbad", "a\0", ""]) assert.throws(() => mergeMetadata({ "X-Title": value }));
});

test("covers routes first, then variants without exceeding the budget", () => {
	const routes = rankRoutes("alpha", routeFor("https://gw.test/v1", "openai-completions"));
	const profiles = optionsFor({ profiles: [client, { ...client, id: "3", headers: { "X-Client-Name": "beta" } }] }, "inference");
	const queue = attempts(routes, profiles);
	assert.equal(queue.length, 8);
	assert.deepEqual(queue.slice(0, 4).map((a) => a.route), routes);
	assert.deepEqual(queue.slice(4, 6).map((a) => a.profile.headers["x-client-name"]), ["alpha", "beta"]);
	assert.equal(attempts([routes[0]], profiles).length, 3);
});

test("each route gets a second chance, and conflicts are local to one model", () => {
	const routes = rankRoutes("alpha", routeFor("https://gw.test/v1", "openai-completions"));
	const extra = { ...project, scope: "both" as const };
	const all = { profiles: [client, extra] };
	const queue = attempts(routes, optionsFor(all, "inference"));
	assert.deepEqual(queue.slice(4).map((item) => item.route), routes);
	const saved = { "X-Client-Name": "beta" };
	assert.deepEqual(optionsFor(all, "inference", saved).map((p) => p.id), ["default", "1"]);
	assert.throws(() => optionsFor({ ...all, lock: "2" }, "inference", saved), /Conflicting/);
	assert.equal(optionsFor({ ...all, lock: "2" }, "inference")[0].headers["x-client-name"], "alpha");
});

test("removing a POST profile never switches Auto Match to a shared GET lock", () => {
	const both = { ...project, scope: "both" as const };
	for (const inferenceLock of ["auto", client.id]) {
		const draft = { profiles: [both, client], lock: both.id, inferenceLock };
		const updated = removeProfiles(draft, true, client.id);
		assert.equal(scoped(updated, "discovery").locked?.id, both.id);
		assert.deepEqual(optionsFor(updated, "inference").map((p) => p.id), ["default", both.id]);
	}
});

test("POST clear keeps GET locks and metadata; auto retains a successful Both hint", () => {
	const both = { ...client, scope: "both" as const };
	const locked = { profiles: [project, both], lock: project.id, nextId: 3 };
	assert.equal(scoped(locked, "inference").locked, undefined);
	assert.equal(optionsFor({ ...locked, inferenceLock: "auto" }, "inference", {}, both)[0].id, client.id);
	const cleared = removeProfiles(locked, true);
	assert.deepEqual(scoped(cleared, "inference").profiles, []);
	assert.equal(scoped(cleared, "discovery").locked?.id, project.id);
	assert.equal(scoped(cleared, "discovery").profiles.length, 2);
	assert.equal(cleared.nextId, 3);
	assert.equal(removeProfiles(locked, false, client.id).lock, project.id);
});
